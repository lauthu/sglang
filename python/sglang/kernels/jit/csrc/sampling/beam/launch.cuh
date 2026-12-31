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
using BeamGroupRecords = tvm::ffi::Array<int64_t>;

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
template <typename BeamGroup>
inline void bind_beam_groups(
    BeamGroups<BeamGroup>& p,                    // Kernel parameters passed by value
    host::SymbolicDevice& dev,                   // Device bound to the projection logits
    int32_t num_beam_groups,                     // Number of records G, excluding CTA offsets
    const BeamGroupRecords& beam_group_records,  // Host [G * record_size_i64], empty in table mode
    const OptionalTensor& beam_group_table,      // Device int64[G * record_size_i64] plus G + 1 offsets for flat decode
    bool flat_grid) {
  constexpr int record_size_i64 = sizeof(BeamGroup) / sizeof(int64_t);
  static_assert(std::is_trivially_copyable_v<BeamGroup>);
  CHECK_HOST(num_beam_groups > 0 && num_beam_groups <= INT32_MAX / RADIX_STATE_I32_COUNT);
  p.num_beam_groups = num_beam_groups;
  if (beam_group_table.has_value()) {
    const int32_t num_cta_offsets = flat_grid ? num_beam_groups + 1 : 0;
    auto device_records = beam_group_table.value();
    host::TensorMatcher({int64_t{num_beam_groups} * record_size_i64 + num_cta_offsets})  //
        .with_device(dev)
        .with_dtype<int64_t>()
        .verify(device_records);
    p.beam_group_table = static_cast<const BeamGroup*>(device_records.data_ptr());
    CHECK_HOST(p.beam_group_table != nullptr);
  } else {
    p.beam_group_table = nullptr;
    CHECK_HOST(
        num_beam_groups <= MAX_INLINE_BEAM_GROUPS && beam_group_records.size() == num_beam_groups * record_size_i64);
    for (int i = 0; i < num_beam_groups; i++) {
      int64_t record[record_size_i64];  // Host staging for one group, copied before the next iteration.
      for (int j = 0; j < record_size_i64; j++)
        record[j] = beam_group_records[i * record_size_i64 + j];
      std::memcpy(&p.inline_beam_groups[i], record, sizeof(BeamGroup));
    }
  }
}
}  // namespace sglang::beam
