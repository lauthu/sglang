// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "launch.cuh"
#include "vocab.cuh"
#include <algorithm>

namespace sglang::beam {
// Bind a logits layout to its cooperative kernels. Vec counts elements per
// load, Partial handles a short final vector and Table selects device records.
template <class T, bool First, int Vec, bool Partial, bool Table>
struct Vocab {
  template <bool ParallelKV>
  using Launcher = Cooperative<vocab_kernel<T, First, Vec, Partial, Table, ParallelKV>>;

  static int32_t capacity(int32_t device) {
    // Both decode variants use the same prepared grid. Query residency before capture.
    const int32_t blocks = Launcher<false>::capacity(device);
    if constexpr (!First) return std::min(blocks, Launcher<true>::capacity(device));
    return blocks;
  }

  // Python admits 8192 < V < 2^30 and at most MAX_WINNERS candidates per
  // request (2 * width with stops). Decode flat IDs require width * V < 2^31.
  // Host views for a launch of R requests and W total beams. logits[num_rows, V]
  // has stride (logit_pitch, 1) in T elements. tokens, parents and scores each
  // expose [W] with a further [2 * W] in the same storage when counts is present.
  // counts similarly exposes [R] survivors followed by [R] finished counts.
  // counts is null without stops. old_kv and new_kv are [W, kv_len] when
  // remapping, null otherwise. scratch[sum(request.total_words)] is contiguous int64.
  // words or table holds R packed VocabRequest records, with no boundaries.
  static void
  run(Tensor logits,
      Tensor tokens,
      Tensor parents,
      Tensor scores,
      OptionalTensor counts,
      OptionalTensor old_kv,
      OptionalTensor new_kv,
      Tensor scratch,
      int64_t kv_pitch,
      int32_t num_requests,
      int32_t blocks,
      Words words,
      OptionalTensor table) {
    using namespace host;
    auto dev = SymbolicDevice{};
    TensorMatcher({-1, -1})
        .with_strides({-1, 1})
        .with_device<kDLCUDA>(dev)
        .with_dtype<T>()
        .ensure_alignment(Vec * sizeof(T))
        .verify(logits);
    TensorMatcher({-1}).with_device<kDLCUDA>(dev).with_dtype<int64_t>().verify(scratch);
    CHECK_HOST((Partial || logits.size(1) % Vec == 0) && logits.size(1) < (1 << 30));
    VocabParams<Table> p{};
    requests(p, num_requests, words, table);
    p.logits = logits.data_ptr();
    p.scratch = static_cast<uint64_t*>(scratch.data_ptr());
    p.logit_pitch = logits.stride(0);
    p.vocab_size = static_cast<int32_t>(logits.size(1));
    p.tokens = static_cast<int64_t*>(tokens.data_ptr());
    p.parents = static_cast<int64_t*>(parents.data_ptr());
    p.scores = static_cast<float*>(scores.data_ptr());
    p.counts = optional_ptr<int64_t>(counts);
    p.total_width = static_cast<int32_t>(tokens.size(0));
    p.kv_pitch = kv_pitch;
    p.kv_len = old_kv.has_value() ? static_cast<int32_t>(old_kv.value().size(1)) : 0;
    p.old_kv = optional_ptr<int32_t>(old_kv);
    p.new_kv = optional_ptr<int32_t>(new_kv);
    // Keep the serial stop router from copying a full warp or more of KV per survivor.
    if constexpr (!First) {
      if (p.counts && p.kv_len >= static_cast<int32_t>(device::kWarpSize)) {
        return Launcher<true>::launch(p, logits.device(), blocks, num_requests);
      }
    }
    Launcher<false>::launch(p, logits.device(), blocks, num_requests);
  }
};
}  // namespace sglang::beam
