// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include "lse.cuh"

namespace sglang::beam {
// Each CTA reduces one row. The two buffers must be contiguous and disjoint.
__global__ void merge_tiles(
    const float2* __restrict__ stats,  // [rows, tiles] K1 (peak, shifted sum) pairs
    float2* out,                       // [rows] merged (peak, log mass) pairs
    int32_t tiles                      // Number of K1 tiles per row
) {
  // CTA-local [WARPS_PER_CTA, 2] FP32 pairs. The first pair holds the final result.
  __shared__ float warp[2 * WARPS_PER_CTA];
  const auto value = reduce_row(stats + int64_t{blockIdx.x} * tiles, tiles, warp);
  if (threadIdx.x == 0) out[blockIdx.x] = value;
}

// The casts borrow both buffers without copying. The caller retains them until the kernel finishes.
inline void merge_tile_stats(
    tvm::ffi::TensorView stats,  // int64[rows, tiles] packed K1 float2 pairs
    tvm::ffi::TensorView out     // float32[rows, 2] peak and log mass per row
) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto rows = SymbolicSize{"rows"};
  TensorMatcher({rows, -1}).with_device<kDLCUDA>(device).with_dtype<int64_t>().verify(stats);
  TensorMatcher({rows, 2}).with_device<kDLCUDA>(device).with_dtype<float>().ensure_alignment(8).verify(out);
  CHECK_HOST(rows.unwrap() <= INT32_MAX && stats.size(1) > 0 && stats.size(1) <= INT32_MAX - THREADS_PER_CTA);
  LaunchKernel(static_cast<uint32_t>(rows.unwrap()), THREADS_PER_CTA, device.unwrap())(
      merge_tiles,
      static_cast<const float2*>(stats.data_ptr()),
      static_cast<float2*>(out.data_ptr()),
      static_cast<int32_t>(stats.size(1)));
}
}  // namespace sglang::beam
