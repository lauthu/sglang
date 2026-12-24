// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "launch.cuh"
#include "trie.cuh"

namespace sglang::beam {
template <int Depth, bool Sparse, bool Table>
struct Trie {
  static constexpr auto kernel = [] {
    if constexpr (Depth == 0)
      return trie_prefill<Table>;
    else
      return trie_decode<(Depth == 2), Sparse, Table>;
  }();
  using Launcher = Cooperative<kernel>;
  static int32_t capacity(int32_t device) {
    const int resident = Launcher::capacity(device);
    if constexpr (Depth == 0) {
      // The number of D0 partials determines FP32 summation order. Keep the
      // reference grid even when a newer compiler allows more resident CTAs.
      const int per_sm = Table || host::runtime::get_cc_major(device) == 12 ? 5 : 4;
      return std::min(resident, per_sm * static_cast<int>(host::runtime::get_sm_count(device)));
    }
    return resident;
  }

  static void
  run(Tensor logits,
      OptionalTensor stats,
      Tensor ptr,
      Tensor children,
      OptionalTensor index,
      OptionalTensor kv,
      Tensor tokens,
      Tensor parents,
      Tensor scores,
      OptionalTensor prefix,
      OptionalTensor old_kv,
      OptionalTensor new_kv,
      Tensor scratch,
      int32_t codes,
      int32_t max_degree,
      int32_t token_start,
      int32_t groups,
      int32_t blocks,
      Words words,
      OptionalTensor table) {
    using namespace host;
    auto dev = SymbolicDevice{};
    TensorMatcher({-1, -1}).with_device<kDLCUDA>(dev).with_dtype<float>().verify(logits);
    TensorMatcher({-1}).with_device<kDLCUDA>(dev).with_dtype<int64_t>().verify(scratch);
    CHECK_HOST(codes > 1 && max_degree >= 0 && max_degree <= codes);
    std::conditional_t<Depth == 0, TriePrefillParams<Table>, TrieDecodeParams<Table>> p{};
    requests(p, groups, words, table, Table && Depth > 0 ? std::min(groups, blocks) + 1 : 0);
    p.logits = static_cast<const float*>(logits.data_ptr());
    p.children = static_cast<const int32_t*>(children.data_ptr());
    p.tokens = static_cast<int64_t*>(tokens.data_ptr());
    p.parents = static_cast<int64_t*>(parents.data_ptr());
    p.scores = static_cast<float*>(scores.data_ptr());
    p.out_prefix = optional_ptr<int64_t>(prefix);
    p.token_start = token_start;
    p.codebook_size = codes;
    p.state = static_cast<int32_t*>(scratch.data_ptr());
    p.winners = reinterpret_cast<uint64_t*>(p.state + groups * STATE_SIZE);
    p.keys = p.winners + groups * BINS;
    if constexpr (Depth == 0) {
      p.vocab_size = static_cast<int32_t>(logits.size(1));
      p.max_degree = max_degree;
      p.mask = optional_ptr<uint8_t>(index);
      p.partial = reinterpret_cast<float*>(p.keys + int64_t{groups} * codes);
    } else {
      p.stats = optional_ptr<float2>(stats);
      p.tiles_per_row = static_cast<int32_t>(stats.value().size(1));
      p.ptr = static_cast<const int32_t*>(ptr.data_ptr());
      p.rank = optional_ptr<int32_t>(index);
      p.req_to_token = optional_ptr<int32_t>(kv);
      p.old_kv = optional_ptr<int32_t>(old_kv);
      p.new_kv = optional_ptr<int32_t>(new_kv);
      p.kv_pitch = kv.has_value() ? kv.value().size(1) : 0;
      p.key_stride = std::min(codes, max_degree + 2);
      const auto keys = tokens.size(0) * p.key_stride;
      p.raw = reinterpret_cast<uint32_t*>(p.keys + keys);
      p.raw_winners = p.raw + keys;
    }
    Launcher::launch(p, logits.device(), blocks, Table && Depth > 0 ? 1 : groups);
  }
};
}  // namespace sglang::beam
