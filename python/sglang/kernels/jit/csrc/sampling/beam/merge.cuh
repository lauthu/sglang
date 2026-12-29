// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include "lse.cuh"

namespace sglang::beam {
// One independent CTA per row. Each int64 in contiguous [rows, tiles] holds
// a K1 float2. Thread zero stores (peak, log mass) in FP32 [rows, 2].
__global__ void merge_tiles(const float2* __restrict__ stats, float2* out, int32_t tiles) {
  __shared__ float warp[2 * WARPS_PER_CTA];
  const auto value = reduce_row(stats + int64_t{blockIdx.x} * tiles, tiles, warp);
  if (threadIdx.x == 0) out[blockIdx.x] = value;
}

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
