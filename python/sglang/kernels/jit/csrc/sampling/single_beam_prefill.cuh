// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "single_beam.cuh"

namespace sglang::single_beam {

// torch.logsumexp reduces a freshly allocated, aligned [1, V] exp tensor.
// Reproduce the FP32 vector accumulators even when the source row is unaligned.
SGL_DEVICE float prefill_partial(const float* row, int n, float shift, int lane, int stride) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int i = lane; i < n / 4; i += stride) {
    const float* p = row + 4 * i;
    v.x += expf(p[0] - shift);
    v.y += expf(p[1] - shift);
    v.z += expf(p[2] - shift);
    v.w += expf(p[3] - shift);
  }
  if (lane < n % 4) v.x += expf(row[n - n % 4 + lane] - shift);
  return ((v.x + v.y) + v.z) + v.w;
}

// The first warp completes a descending-offset sum. Only thread 0 needs
// the result. The caller synchronizes before reusing scratch.
SGL_DEVICE float prefill_sum(float x, float* scratch) {
  int t = threadIdx.x;
#pragma unroll
  for (int step = kReductionThreads / 2; step >= 32; step /= 2) {
    if (t >= step && t < 2 * step) scratch[t] = x;
    __syncthreads();
    if (t < step) x += scratch[t + step];
  }
  if (t < 32) {
#pragma unroll
    for (int step = 16; step > 0; step /= 2)
      x += __shfl_down_sync(0xffffffffu, x, step);
  }
  return x;
}

SGL_DEVICE float prefill_max(float a, float b) {
  return isnan(b) || b > a ? b : a;
}

SGL_DEVICE float prefill_warp_max(float x) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    x = prefill_max(x, __shfl_down_sync(0xffffffffu, x, step));
  return x;
}

SGL_DEVICE float prefill_block_max(float x, float2* warp) {
  const int t = threadIdx.x;
  float m = prefill_warp_max(x);
  if (t % 32 == 0) warp[t / 32].x = m;
  __syncthreads();
  if (t < 32) {
    m = prefill_warp_max(t < 8 ? warp[t].x : -CUDART_INF_F);
    if (t == 0) warp[0].x = m;
  }
  __syncthreads();
  return warp[0].x;
}

// Contiguous FP32 [1,V] uses 512 logical threads for V >= 2048. ATen
// splits the input at 256 values per thread. The host checks that the
// device grid limit does not reduce the resulting logical block count.
SGL_DEVICE int prefill_blocks(int columns) {
  constexpr int width = 2 * kReductionThreads;
  return columns > 255 * width ? (columns + 16 * width - 1) / (16 * width) : 1;
}

// Emulate the first 512 -> 256 addition using two lanes per thread.
SGL_DEVICE float prefill_partial_sum(const float* row, int columns, float shift) {
  __shared__ float scratch[kReductionThreads];
  const int lane = blockIdx.x * 2 * kReductionThreads + threadIdx.x;
  const int stride = prefill_blocks(columns) * 2 * kReductionThreads;
  float a = prefill_partial(row, columns, shift, lane, stride);
  float b = prefill_partial(row, columns, shift, lane + kReductionThreads, stride);
  return prefill_sum(a + b, scratch);
}

}  // namespace sglang::single_beam
