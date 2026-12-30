// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>

#include <tvm/ffi/container/array.h>

#include "params.cuh"
#include <cstring>

namespace sglang::beam {
using Tensor = tvm::ffi::TensorView;
using OptionalTensor = tvm::ffi::Optional<Tensor>;
using RequestRecords = tvm::ffi::Array<int64_t>;

// The compiler chooses static shared memory and register allocation per
// specialization. Use the same kernel for the occupancy query and launch.
template <auto Kernel>
struct Cooperative {
  static int32_t capacity(int32_t device) {
    return host::init_once(device, [&]() -> int32_t {
      int supported;
      CHECK_CUDA(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
      if (!supported) return 0;
      return static_cast<int32_t>(
          host::runtime::get_blocks_per_sm(Kernel, THREADS_PER_CTA) * host::runtime::get_sm_count(device));
    });
  }

  // CUDA copies p by value. Its device pointers borrow caller-owned
  // buffers through kernel completion, including each graph replay.
  template <class Params>
  static void launch(const Params& p, DLDevice device, int32_t grid_x_ctas, int32_t grid_rows) {
    CHECK_HOST(grid_x_ctas > 0 && grid_rows > 0 && int64_t{grid_x_ctas} * grid_rows <= capacity(device.device_id));
    host::LaunchKernel(dim3(grid_x_ctas, grid_rows), THREADS_PER_CTA, device, 0).enable_cooperative(true)(Kernel, p);
  }
};

// Borrow the data address as T* or return nullptr if absent. The caller must
// ensure a compatible dtype and layout. The pointer carries no shape or strides.
template <typename T>
inline T* optional_ptr(const OptionalTensor& t) {
  return t.has_value() ? static_cast<T*>(t.value().data_ptr()) : nullptr;
}

// Copy inline records by value or borrow the device table described in params.cuh.
template <typename Request>
inline void bind_requests(
    Requests<Request>& p,                   // Kernel parameters passed by value
    host::SymbolicDevice& dev,              // Device bound to the projection logits
    int32_t num_requests,                   // Number of records R, excluding CTA offsets
    const RequestRecords& request_records,  // Host [R * record_size_i64], empty in table mode
    const OptionalTensor& request_table,    // Device int64[R * record_size_i64 + num_cta_offsets]
    int32_t num_cta_offsets = 0             // Trailing int64 CTA boundaries for decode only
) {
  constexpr int record_size_i64 = sizeof(Request) / sizeof(int64_t);
  static_assert(std::is_trivially_copyable_v<Request>);
  CHECK_HOST(num_requests > 0 && num_requests <= INT32_MAX / RADIX_STATE_I32_COUNT);
  p.num_requests = num_requests;
  if (request_table.has_value()) {
    auto device_records = request_table.value();
    host::TensorMatcher({int64_t{num_requests} * record_size_i64 + num_cta_offsets})  //
        .with_device(dev)
        .with_dtype<int64_t>()
        .verify(device_records);
    p.request_table = static_cast<const Request*>(device_records.data_ptr());
    CHECK_HOST(p.request_table != nullptr);
  } else {
    p.request_table = nullptr;
    CHECK_HOST(num_requests <= MAX_INLINE_REQUESTS && request_records.size() == num_requests * record_size_i64);
    for (int i = 0; i < num_requests; i++) {
      int64_t record[record_size_i64];  // Host staging for one request, copied before the next iteration.
      for (int j = 0; j < record_size_i64; j++)
        record[j] = request_records[i * record_size_i64 + j];
      std::memcpy(&p.inline_requests[i], record, sizeof(Request));
    }
  }
}
}  // namespace sglang::beam
