// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/warp.cuh>

#include "single_beam.cuh"
#include "single_beam_radix.cuh"
#include <bit>

namespace sglang::single_beam {

// Match tl.exp's rounded scale and non-FTZ ex2.approx.
SGL_DEVICE float legacy_exp(float x) {
  float out;
  asm("ex2.approx.f32 %0, %1;" : "=f"(out) : "f"(__fmul_rn(x, 0x1.715476p+0f)));
  return out;
}

template <bool Sum>
SGL_DEVICE float legacy_block_reduce(float x, float2* warp) {
  const int t = threadIdx.x;
  x = Sum ? device::warp::reduce_sum<32>(x) : device::warp::reduce_max<32>(x);
  if (t % 32 == 0) warp[t / 32].x = x;
  __syncthreads();
  x = warp[t % 8].x;
  x = Sum ? device::warp::reduce_sum<8>(x) : device::warp::reduce_max<8>(x);
  __syncthreads();
  return x;
}

// Replay _row_logsumexp_kernel's 16K blocks, including its per-thread tree.
// While the logits are in registers, publish one sortable maximum per 128
// columns in the upper word of the corresponding radix key.
template <int Vec, typename T>
SGL_DEVICE float2 legacy_row_norm_impl(const T* row, int vocab, float2* warp, Key* maxima) {
  static_assert(kBlock == 256 && (Vec == 1 || Vec == 4 || Vec == 8));
  constexpr int lanes = 128 / Vec;
  const int t = threadIdx.x;
  __shared__ uint32_t partial[Vec == 1 ? 512 : 1];
  float m = -CUDART_INF_F, sum = 0.f;
#pragma unroll 1
  for (int base = 0; base < vocab; base += 16384) {
    device::AlignedVector<T, Vec> x[64 / Vec];
    float mine = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 64 / Vec; ++i) {
      const int col = base + (i * kBlock + t) * Vec;
      if (col < vocab)
        x[i].load(row + col);
      else
        x[i].fill(device::cast<T>(-CUDART_INF_F));
      float part = -CUDART_INF_F;
#pragma unroll
      for (int j = 0; j < Vec; ++j)
        part = fmaxf(part, device::cast<float>(x[i][j]));
      mine = fmaxf(mine, part);
      if (maxima) {
        const uint32_t key =
            Vec == 8 ? sortable(device::warp::reduce_max<16>(part)) : __reduce_max_sync(0xffffffffu, sortable(part));
        if constexpr (Vec == 1) {
          if (t % 32 == 0) partial[i * 8 + t / 32] = key;
        } else if (t % lanes == 0 && col < vocab) {
          maxima[col / 128] = Key(key) << 32;
        }
      }
    }
    const float mb = legacy_block_reduce<false>(mine, warp);
    if constexpr (Vec == 1) {
      // In the scalar layout each tile spans four adjacent warps.
      if (maxima && t < 128 && base + t * 128 < vocab) {
        const auto* p = partial + t * 4;
        maxima[base / 128 + t] = Key(max(max(p[0], p[1]), max(p[2], p[3]))) << 32;
      }
    }
    float v[64];
#pragma unroll
    for (int j = 0; j < 64; ++j)
      v[j] = legacy_exp(device::cast<float>(x[j / Vec][j % Vec]) - mb);
    // Blackwell reduces FP32x2 pairs, then combines the two components.
#if __CUDA_ARCH__ >= 1000
    constexpr int pack = 2;
#else
    constexpr int pack = 1;
#endif
#pragma unroll
    for (int d = pack; d < 64; d *= 2) {
#pragma unroll
      for (int i = 0; i < 64; i += 2 * d) {
#pragma unroll
        for (int j = 0; j < pack; ++j)
          v[i + j] = __fadd_rn(v[i + j], v[i + j + d]);
      }
    }
    const float s = legacy_block_reduce<true>(pack == 2 ? __fadd_rn(v[0], v[1]) : v[0], warp);
    const float next = fmaxf(m, mb);
    const float a = legacy_exp(m == next ? 0.f : m - next);
    const float b = legacy_exp(mb == next ? 0.f : mb - next);
    sum = __fmaf_rn(sum, a, __fmul_rn(isinf(mb) ? 1.f : s, b));
    m = next;
  }
  return make_float2(m, logf(sum));
}

template <typename T>
SGL_DEVICE float2 legacy_row_norm(const T* row, int vocab, float2* warp, Key* maxima = nullptr) {
  // Triton specializes on divisibility by 16 of both the stride and mask.
  return vocab % 16 == 0 ? legacy_row_norm_impl<16 / sizeof(T)>(row, vocab, warp, maxima)
                         : legacy_row_norm_impl<1>(row, vocab, warp, maxima);
}

template <typename T>
__global__ void probe_norm_kernel(const T* input, float2* out, int vocab) {
  __shared__ float2 warp[8];
  const auto norm = legacy_row_norm(input + int64_t(blockIdx.x) * vocab, vocab, warp);
  if (!threadIdx.x) out[blockIdx.x] = norm;
}

template <typename T>
void probe_norm(tvm::ffi::TensorView input, tvm::ffi::TensorView out) {
  using namespace host;
  SymbolicSize rows{"rows"}, cols{"vocab"};
  SymbolicDevice device;
  TensorMatcher({rows, cols}).with_device<kDLGPU>(device).with_dtype<T>().verify(input);
  TensorMatcher({rows, 2}).with_dtype<float>().with_device(device).ensure_alignment(8).verify(out);
  CHECK_HOST(rows.unwrap() > 0 && rows.unwrap() <= 4096 && cols.unwrap() > 8192 && cols.unwrap() <= INT32_MAX / 2);
  CHECK_HOST(std::bit_cast<uintptr_t>(input.data_ptr()) % 16 == 0);
  LaunchKernel(dim3(static_cast<uint32_t>(rows.unwrap())), kBlock, device.unwrap())(
      probe_norm_kernel<T>,
      static_cast<const T*>(input.data_ptr()),
      static_cast<float2*>(out.data_ptr()),
      static_cast<int>(cols.unwrap()));
}

}  // namespace sglang::single_beam
