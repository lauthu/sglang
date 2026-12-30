// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include "lse.cuh"

namespace sglang::beam {
// Each CTA reduces one row. The two buffers must be contiguous and disjoint.
__global__ void merge_tiles(
    const float2* __restrict__ tile_stats,  // [rows, tiles_per_row] K1 (tile_peak, shifted_sum) pairs
    float2* normalizers,                    // [rows] (row_peak, log(shifted_sum)) pairs
    int32_t tiles_per_row                   // Number of K1 tiles per row
) {
  // Shared FP32 [WARPS_PER_CTA, 2]. The first pair holds the row normalizer after reduction.
  __shared__ float warp_scratch[2 * WARPS_PER_CTA];
  const auto normalizer = reduce_row(tile_stats + int64_t{blockIdx.x} * tiles_per_row, tiles_per_row, warp_scratch);
  if (threadIdx.x == 0) normalizers[blockIdx.x] = normalizer;
}

// The casts borrow both buffers without copying. The caller retains them until the kernel finishes.
inline void merge_tile_stats(
    tvm::ffi::TensorView tile_stats,  // int64[rows, tiles_per_row] packed K1 float2 pairs
    tvm::ffi::TensorView normalizers  // float32[rows, 2] one normalizer pair per row
) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto rows = SymbolicSize{"rows"};
  TensorMatcher({rows, -1}).with_device<kDLCUDA>(device).with_dtype<int64_t>().verify(tile_stats);
  TensorMatcher({rows, 2}).with_device<kDLCUDA>(device).with_dtype<float>().ensure_alignment(8).verify(normalizers);
  CHECK_HOST(rows.unwrap() <= INT32_MAX && tile_stats.size(1) > 0 && tile_stats.size(1) <= INT32_MAX - THREADS_PER_CTA);
  LaunchKernel(static_cast<uint32_t>(rows.unwrap()), THREADS_PER_CTA, device.unwrap())(
      merge_tiles,
      static_cast<const float2*>(tile_stats.data_ptr()),
      static_cast<float2*>(normalizers.data_ptr()),
      static_cast<int32_t>(tile_stats.size(1)));
}
}  // namespace sglang::beam
