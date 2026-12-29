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
using Words = tvm::ffi::Array<int64_t>;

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
  static void launch(const Params& p, DLDevice device, int32_t blocks, int32_t grid_rows) {
    CHECK_HOST(blocks > 0 && grid_rows > 0 && int64_t{blocks} * grid_rows <= capacity(device.device_id));
    host::LaunchKernel(dim3(blocks, grid_rows), THREADS_PER_CTA, device, 0).enable_cooperative(true)(Kernel, p);
  }
};

// Borrow T[t.shape...] with the caller-supplied logical shape and strides,
// or return null for an absent tensor. Casting preserves the base address
// and exposes t's storage in units of T (e.g. one float2 per packed int64).
template <typename T>
inline T* optional_ptr(const OptionalTensor& t) {
  return t.has_value() ? static_cast<T*>(t.value().data_ptr()) : nullptr;
}

// The stride of each row-major record is sizeof(Request) / sizeof(int64_t) words.
template <typename Request>
inline void requests(
    Requests<Request>& p,                 // Kernel parameters passed by value
    int32_t num_requests,                 // Number of records R, excluding CTA offsets
    const Words& words,                   // Host [R * stride] copied into inline_requests, empty in table mode
    const OptionalTensor& request_table,  // Borrowed device int64[R * stride + num_cta_offsets]
    int32_t num_cta_offsets = 0           // Trailing CTA group boundaries for table-based Trie decode only
) {
  constexpr int stride = sizeof(Request) / sizeof(int64_t);
  static_assert(std::is_trivially_copyable_v<Request>);
  CHECK_HOST(num_requests > 0 && num_requests <= INT32_MAX / RADIX_STATE_INTS);
  p.num_requests = num_requests;
  if (request_table.has_value()) {
    auto records = request_table.value();
    host::TensorMatcher({int64_t{num_requests} * stride + num_cta_offsets})  //
        .with_device<kDLCUDA>()
        .with_dtype<int64_t>()
        .verify(records);
    p.request_table = static_cast<const Request*>(records.data_ptr());
    CHECK_HOST(p.request_table != nullptr);
  } else {
    p.request_table = nullptr;
    CHECK_HOST(num_requests <= MAX_INLINE_REQUESTS && words.size() == num_requests * stride);
    for (int i = 0; i < num_requests; i++) {
      int64_t record[stride];  // Host staging for one request, copied before the next iteration.
      for (int j = 0; j < stride; j++)
        record[j] = words[i * stride + j];
      std::memcpy(&p.inline_requests[i], record, sizeof(Request));
    }
  }
}
}  // namespace sglang::beam
