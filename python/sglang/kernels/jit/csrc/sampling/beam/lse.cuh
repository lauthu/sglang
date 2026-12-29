// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/sampling.cuh>

#include "params.cuh"
#include <math_constants.h>

namespace sglang::device::beam::ptx {

// The native normalizer preserves subnormals. K1 tile pairs use FTZ.
SGL_DEVICE float ex2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
SGL_DEVICE float max_nan(float a, float b) {
  float y;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
}  // namespace sglang::device::beam::ptx

namespace sglang::beam {

// Reduction buffers are required, disjoint and contiguous. Indices count
// elements of the pointed-to type. Each CTA owns its shared storage.

using device::beam::ptx::max_nan;
SGL_DEVICE float exp_fast(float x) {
  return device::activation::ptx::ex2_approx_ftz(__fmul_rn(x, device::math::log2e));
}
SGL_DEVICE float log_fast(float x) {
  return __fmul_rn(device::ptx::lg2_approx_ftz(x), device::math::loge2);
}

// All threads participate. The first barrier publishes one float per warp
// in shared warp[WARPS_PER_CTA], indexed by warp ID. The final barrier
// lets the caller reuse that storage immediately.
template <bool Add>
SGL_DEVICE float block_reduce(float x, float* warp) {
  const int t = threadIdx.x;
#pragma unroll
  for (int step = 16; step; step >>= 1) {
    const float y = __shfl_xor_sync(0xffffffff, x, step);
    x = Add ? __fadd_rn(x, y) : max_nan(x, y);
  }
  if (t % 32 == 0) warp[t / 32] = x;
  __syncthreads();
  x = warp[t % WARPS_PER_CTA];
#pragma unroll
  for (int step = WARPS_PER_CTA / 2; step; step >>= 1) {
    const float y = __shfl_xor_sync(0xffffffff, x, step);
    x = Add ? __fadd_rn(x, y) : max_nan(x, y);
  }
  __syncthreads();
  return x;
}

// Each K1 pair holds (peak, sum(exp(logit - peak))). Rescale both sums
// to the higher peak before combining them in the reference operand order.
SGL_DEVICE float2 merge_pair(float2 a, float2 b) {
  const float m = fmaxf(a.x, b.x);
  const float scale = m == -CUDART_INF_F ? 0.f : m;
  // Round the incoming mass before fusing the accumulated product.
  const float x = exp_fast(__fsub_rn(a.x, scale));
  const float y = exp_fast(__fsub_rn(b.x, scale));
  return {m, __fmaf_rn(a.y, x, __fmul_rn(b.y, y))};
}

template <int Width>
SGL_DEVICE float2 butterfly(float2 v) {
#pragma unroll
  for (int step = 1; step < Width; step *= 2)
    v = merge_pair(v, {__shfl_xor_sync(0xffffffff, v.x, step), __shfl_xor_sync(0xffffffff, v.y, step)});
  return v;
}

// Keep the 256-thread tile assignment and warp butterfly identical for
// standalone merge, single-row decode and multi-row decode.
// Global stats[tiles] is one read-only row of K1 float2 pairs in tile order.
SGL_DEVICE float2 row_warp_partial(const float2* __restrict__ stats, int tiles) {
  float2 v{-CUDART_INF_F, 0.f};
  for (int i = threadIdx.x; i < tiles; i += THREADS_PER_CTA)
    v = merge_pair(v, stats[i]);
  return butterfly<32>(v);
}

// Both the standalone merge and D1/D2 consume the same packed K1 partials.
// Global stats[tiles] holds one row. Shared warp[WARPS_PER_CTA, 2] stores
// consecutive FP32 (peak, shifted sum) pairs at stride two per warp.
// Warp zero merges the warp leaders' pairs and broadcasts (peak, log mass)
// through warp[0:2]. All threads must read it before the next row.
SGL_DEVICE float2 reduce_row(const float2* __restrict__ stats, int tiles, float* warp) {
  const int t = threadIdx.x;
  float2 v = row_warp_partial(stats, tiles);
  if (t % 32 == 0) {
    warp[2 * (t / 32)] = v.x;
    warp[2 * (t / 32) + 1] = v.y;
  }
  __syncthreads();
  if (t < 32) {
    v = t < WARPS_PER_CTA ? float2{warp[2 * t], warp[2 * t + 1]} : float2{-CUDART_INF_F, 0.f};
    v = butterfly<WARPS_PER_CTA>(v);
    if (t == 0) {
      warp[0] = v.x;
      warp[1] = v.x == -CUDART_INF_F ? 0.f : log_fast(v.y);
    }
  }
  __syncthreads();
  v = {warp[0], warp[1]};
  __syncthreads();
  return v;
}
}  // namespace sglang::beam
