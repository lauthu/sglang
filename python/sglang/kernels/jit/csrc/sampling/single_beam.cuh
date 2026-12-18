// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <math_constants.h>

namespace sglang::single_beam {

constexpr int kNumTiles = 1187;
constexpr int kReductionThreads = 256;

// Input rows are in K1 order, with all leaders followed by member tails.
// Output offsets are local to this launch, even for non-adjacent requests.
template <typename Group>
SGL_DEVICE int32_t beam_input_row(const Group& g, int32_t row) {
  return row == 0 ? g.leader : g.tail + (row - 1);
}

template <typename Kernel>
int32_t capacity(Kernel kernel, DLDevice device) {
  int supported;
  CHECK_CUDA(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device.device_id));
  if (!supported) return 0;
  const auto resident = host::runtime::get_blocks_per_sm(kernel, kReductionThreads);
  return static_cast<int32_t>(resident * host::runtime::get_sm_count(device.device_id));
}

// Preserve the FP32 operations and butterfly tree of _MergeLseKernel. The FMA
// contraction can differ across CuTe compiler builds and reduction levels.
SGL_DEVICE float2 merge_pair(float2 a, float2 b, int mode) {
  float m = fmaxf(a.x, b.x);
  float scale = m == -CUDART_INF_F ? 0.f : m;
  float la = __expf(__fsub_rn(a.x, scale));
  float lb = __expf(__fsub_rn(b.x, scale));
  float x = __fmul_rn(a.y, la), y = __fmul_rn(b.y, lb);
  float sum = mode == 0 ? __fmaf_rn(a.y, la, y) : mode == 1 ? __fmaf_rn(b.y, lb, x) : __fadd_rn(x, y);
  return make_float2(m, sum);
}

template <int Levels>
SGL_DEVICE float2 butterfly(float2 v, int mode) {
#pragma unroll
  for (int i = 0; i < Levels; ++i) {
    float2 p = make_float2(__shfl_xor_sync(0xffffffffu, v.x, 1 << i), __shfl_xor_sync(0xffffffffu, v.y, 1 << i));
    v = merge_pair(v, p, mode);
  }
  return v;
}

template <int Tiles = 0>
SGL_DEVICE float2 reduce_lane(const float2* __restrict__ stats, int mode, int tiles = Tiles) {
  float2 v = make_float2(-CUDART_INF_F, 0.f);
#pragma unroll(Tiles == 0 ? 1 : (Tiles + kReductionThreads - 1) / kReductionThreads)
  for (int i = threadIdx.x; i < tiles; i += kReductionThreads)
    v = merge_pair(v, stats[i], mode);
  return v;
}

// All 256 threads participate. The caller supplies scratch for eight warps.
SGL_DEVICE float2 reduce_row(const float2* __restrict__ stats, float2* warp, int mode, int tiles = kNumTiles) {
  const int t = threadIdx.x;
  const float2 empty = make_float2(-CUDART_INF_F, 0.f);
  float2 v = tiles == kNumTiles ? reduce_lane<kNumTiles>(stats, mode % 3) : reduce_lane(stats, mode % 3, tiles);
  v = butterfly<5>(v, mode / 3 % 3);
  if (t % 32 == 0) warp[t / 32] = v;
  __syncthreads();
  if (t < 32) {
    float2 w = butterfly<3>(t < 8 ? warp[t] : empty, mode / 9);
    if (t == 0) warp[0] = make_float2(w.x, w.x == -CUDART_INF_F ? 0.f : __logf(w.y));
  }
  __syncthreads();
  float2 result = warp[0];
  __syncthreads();
  return result;
}

}  // namespace sglang::single_beam
