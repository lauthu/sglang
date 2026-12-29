// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include "lse.cuh"

namespace sglang::beam {
// Both global buffers are required, contiguous and disjoint for the launch.
// CTA r reads stats[rows, tiles] at r * tiles in float2 units. Thread zero
// stores (peak, log mass) at out[r] in the float2 output [rows].
__global__ void merge_tiles(const float2* __restrict__ stats, float2* out, int32_t tiles) {
  // CTA-local [WARPS_PER_CTA, 2] FP32 pairs. The first pair holds the final result.
  __shared__ float warp[2 * WARPS_PER_CTA];
  const auto value = reduce_row(stats + int64_t{blockIdx.x} * tiles, tiles, warp);
  if (threadIdx.x == 0) out[blockIdx.x] = value;
}

// Both casts below borrow device storage without copying. Each int64 in
// stats[rows, tiles] holds one K1 float2, and out[rows, 2] has two FP32
// elements per float2. The caller retains both buffers until the kernel finishes.
inline void merge_tile_stats(tvm::ffi::TensorView stats, tvm::ffi::TensorView out) {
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
