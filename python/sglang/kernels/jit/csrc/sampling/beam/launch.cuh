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
          host::runtime::get_blocks_per_sm(Kernel, BLOCK) * host::runtime::get_sm_count(device));
    });
  }

  template <class Params>
  static void launch(const Params& p, DLDevice device, int32_t blocks, int32_t teams) {
    CHECK_HOST(blocks > 0 && teams > 0 && int64_t{blocks} * teams <= capacity(device.device_id));
    host::LaunchKernel(dim3(blocks, teams), BLOCK, device, 0).enable_cooperative(true)(Kernel, p);
  }
};

template <typename T>
inline T* optional_ptr(const OptionalTensor& t) {
  return t.has_value() ? static_cast<T*>(t.value().data_ptr()) : nullptr;
}

template <typename Group, bool Table>
inline void requests(
    Requests<Group, Table>& p,
    int32_t groups,
    const Words& words,
    const OptionalTensor& table,
    int32_t boundaries = 0) {
  constexpr int stride = sizeof(Group) / sizeof(int64_t);
  static_assert(std::is_trivially_copyable_v<Group>);
  CHECK_HOST(groups > 0 && groups <= INT32_MAX / STATE_SIZE);
  p.groups = groups;
  if constexpr (Table) {
    CHECK_HOST(table.has_value());
    auto records = table.value();
    host::TensorMatcher({int64_t{groups} * stride + boundaries})  //
        .with_device<kDLCUDA>()
        .with_dtype<int64_t>()
        .verify(records);
    p.records = static_cast<const Group*>(records.data_ptr());
  } else {
    CHECK_HOST(groups <= INLINE_GROUPS && words.size() == groups * stride);
    for (int i = 0; i < groups; i++) {
      int64_t record[stride];
      for (int j = 0; j < stride; j++)
        record[j] = words[i * stride + j];
      std::memcpy(&p.records[i], record, sizeof(Group));
    }
  }
}
}  // namespace sglang::beam
