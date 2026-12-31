// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/sampling.cuh>

#include "params.cuh"
#include <math_constants.h>

namespace sglang::device::beam::ptx {

SGL_DEVICE float max_nan(float a, float b) {
  float y;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
}  // namespace sglang::device::beam::ptx

namespace sglang::beam {

// Reduction buffers are contiguous and disjoint. Each CTA owns its shared storage.

using device::beam::ptx::max_nan;
SGL_DEVICE float exp_fast(float x) {
  return device::activation::ptx::ex2_approx_ftz(__fmul_rn(x, device::math::log2e));
}
SGL_DEVICE float log_fast(float x) {
  return __fmul_rn(device::ptx::lg2_approx_ftz(x), device::math::loge2);
}

// All threads participate. The first barrier publishes one float per warp
// in shared warp_scratch[WARPS_PER_CTA], indexed by warp ID. The final barrier
// lets the caller reuse that storage immediately.
template <bool Add>
SGL_DEVICE float block_reduce(float x, float* warp_scratch) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int step = 16; step; step >>= 1) {
    const float y = __shfl_xor_sync(0xffffffff, x, step);
    x = Add ? __fadd_rn(x, y) : max_nan(x, y);
  }
  if (tid % 32 == 0) warp_scratch[tid / 32] = x;
  __syncthreads();
  x = warp_scratch[tid % WARPS_PER_CTA];
#pragma unroll
  for (int step = WARPS_PER_CTA / 2; step; step >>= 1) {
    const float y = __shfl_xor_sync(0xffffffff, x, step);
    x = Add ? __fadd_rn(x, y) : max_nan(x, y);
  }
  __syncthreads();
  return x;
}

// LSE pairs for decode and standalone merge, with one FP32 value per column.
// K1 tile      | tile_peak | sum(exp(logit - tile_peak)) |
// Merged row   | row_peak  | sum(exp(logit - row_peak))  |
// Normalizer   | row_peak  | log(shifted_sum)            |
// Rescale both shifted sums to the higher peak before merging. An all-masked row returns (-inf, 0).
SGL_DEVICE float2 merge_pair(float2 accumulated, float2 incoming) {
  const float merged_peak = fmaxf(accumulated.x, incoming.x);
  const float shift = merged_peak == -CUDART_INF_F ? 0.f : merged_peak;
  // Round the scaled incoming sum before the FMA. Swapping the two pairs can change rounding.
  const float accumulated_scale = exp_fast(__fsub_rn(accumulated.x, shift));
  const float incoming_scale = exp_fast(__fsub_rn(incoming.x, shift));
  return {merged_peak, __fmaf_rn(accumulated.y, accumulated_scale, __fmul_rn(incoming.y, incoming_scale))};
}

template <int Width>
SGL_DEVICE float2 butterfly(float2 lse_pair) {
#pragma unroll
  for (int step = 1; step < Width; step *= 2)
    lse_pair = merge_pair(
        lse_pair, {__shfl_xor_sync(0xffffffff, lse_pair.x, step), __shfl_xor_sync(0xffffffff, lse_pair.y, step)});
  return lse_pair;
}

// Keep the 256-thread tile assignment and warp butterfly identical for
// standalone merge, CTAPerRow decode and WarpPerRow decode.
// Global tile_stats[tiles_per_row] holds one row of K1 float2 pairs in tile order.
SGL_DEVICE float2 row_warp_partial(const float2* __restrict__ tile_stats, int tiles_per_row) {
  float2 lse_pair{-CUDART_INF_F, 0.f};
  for (int i = threadIdx.x; i < tiles_per_row; i += THREADS_PER_CTA)
    lse_pair = merge_pair(lse_pair, tile_stats[i]);
  return butterfly<32>(lse_pair);
}

// Standalone merge and CTAPerRow decode reduce one global tile_stats[tiles_per_row] slice.
// Each warp writes its pair to shared warp_scratch[WARPS_PER_CTA, 2]. Warp 0 merges the pairs
// and broadcasts the normalizer through warp_scratch[0:2]. The last barrier protects readers before reuse.
SGL_DEVICE float2 reduce_row(const float2* __restrict__ tile_stats, int tiles_per_row, float* warp_scratch) {
  const int tid = threadIdx.x;
  float2 row_stats = row_warp_partial(tile_stats, tiles_per_row);
  if (tid % 32 == 0) {
    warp_scratch[2 * (tid / 32)] = row_stats.x;
    warp_scratch[2 * (tid / 32) + 1] = row_stats.y;
  }
  __syncthreads();
  if (tid < 32) {
    row_stats =
        tid < WARPS_PER_CTA ? float2{warp_scratch[2 * tid], warp_scratch[2 * tid + 1]} : float2{-CUDART_INF_F, 0.f};
    row_stats = butterfly<WARPS_PER_CTA>(row_stats);
    if (tid == 0) {
      warp_scratch[0] = row_stats.x;
      warp_scratch[1] = row_stats.x == -CUDART_INF_F ? 0.f : log_fast(row_stats.y);
    }
  }
  __syncthreads();
  row_stats = {warp_scratch[0], warp_scratch[1]};
  __syncthreads();
  return row_stats;
}
}  // namespace sglang::beam
