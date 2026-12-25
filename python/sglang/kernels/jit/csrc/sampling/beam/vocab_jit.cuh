// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "launch.cuh"
#include "vocab.cuh"

namespace sglang::beam {
template <class T, bool First, int Vec, bool Partial, bool Table>
struct Vocab : Cooperative<vocab_kernel<T, First, Vec, Partial, Table>> {
  // Python admits 8192 < V < 2^30 and at most BINS candidates (2W with active stops).
  // Decode uses W <= 256 and W * V < 2^31 for flat IDs, even with a padded pitch.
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
      int32_t groups,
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
    requests(p, groups, words, table);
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
    Vocab::launch(p, logits.device(), blocks, groups);
  }
};
}  // namespace sglang::beam
