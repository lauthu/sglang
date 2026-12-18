// SPDX-License-Identifier: Apache-2.0

#include "single_beam.cuh"

namespace sglang::single_beam {

__global__ void probe_kernel(const float2* __restrict__ stats, float2* out, int tiles) {
  __shared__ float2 warp[8];
  float2 x = reduce_row(stats + int64_t(blockIdx.x) * tiles, warp, blockIdx.y, tiles);
  if (threadIdx.x == 0) out[blockIdx.y * gridDim.x + blockIdx.x] = x;
}

void probe(tvm::ffi::TensorView stats, tvm::ffi::TensorView out) {
  using namespace host;
  SymbolicSize rows{"rows"}, tiles{"tiles"};
  SymbolicDevice device;
  TensorMatcher({rows, tiles})  //
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(8)
      .verify(stats);
  TensorMatcher({27, rows, 2})  //
      .with_dtype<float>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(8)
      .verify(out);
  CHECK_HOST(rows.unwrap() > 0 && rows.unwrap() <= 4096);
  CHECK_HOST(tiles.unwrap() > 0 && tiles.unwrap() <= INT32_MAX / 128 + 1);
  LaunchKernel(dim3(static_cast<uint32_t>(rows.unwrap()), 27), kReductionThreads, device.unwrap())(
      probe_kernel,
      static_cast<const float2*>(stats.data_ptr()),
      static_cast<float2*>(out.data_ptr()),
      static_cast<int>(tiles.unwrap()));
}

}  // namespace sglang::single_beam
