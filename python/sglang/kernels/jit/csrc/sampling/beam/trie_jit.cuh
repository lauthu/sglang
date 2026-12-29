// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "launch.cuh"
#include "trie.cuh"

namespace sglang::beam {
// Select a depth-specific kernel and bind the validated tensor views to its workspace.
template <int Depth, bool Sparse, bool Table>
struct Trie {
  static constexpr auto kernel = [] {
    if constexpr (Depth == 0)
      return trie_prefill<Table>;
    else
      return trie_decode<(Depth == 2), Sparse, Table>;
  }();
  using Launcher = Cooperative<kernel>;
  using MultiRowLauncher = Cooperative<trie_decode<(Depth == 2), Sparse, false, true>>;
  static int32_t capacity(int32_t device) {
    const int resident = Launcher::capacity(device);
    if constexpr (Depth == 0) {
      // D0 emits one FP32 partial per CTA. Cap residency at the reference grid
      // to preserve summation order even when the compiler fits more CTAs.
      const int reference_per_sm = Table || host::runtime::get_cc_major(device) == 12 ? 5 : 4;
      return std::min(resident, reference_per_sm * static_cast<int>(host::runtime::get_sm_count(device)));
    }
    // The grid is prepared before the width and degree are known.
    if constexpr (Depth > 0 && !Table) return std::min(resident, MultiRowLauncher::capacity(device));
    return resident;
  }

  // D0 reads [rows, vocab] logits with C <= 16384. D1/D2 read [rows, C] logits
  // with C <= 8192 and one packed K1 stats row per logit row. All widths fit MAX_WINNERS.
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
      int32_t num_requests,
      int32_t blocks,
      Words words,
      OptionalTensor table) {
    using namespace host;
    auto dev = SymbolicDevice{};
    TensorMatcher({-1, -1}).with_device<kDLCUDA>(dev).with_dtype<float>().verify(logits);
    TensorMatcher({-1}).with_device<kDLCUDA>(dev).with_dtype<int64_t>().verify(scratch);
    CHECK_HOST(codes > 1 && max_degree >= 0 && max_degree <= codes);
    std::conditional_t<Depth == 0, TriePrefillParams<Table>, TrieDecodeParams<Table>> p{};
    requests(p, num_requests, words, table, Table && Depth > 0 ? std::min(num_requests, blocks) + 1 : 0);
    p.logits = static_cast<const float*>(logits.data_ptr());
    p.children = static_cast<const int32_t*>(children.data_ptr());
    p.tokens = static_cast<int64_t*>(tokens.data_ptr());
    p.parents = static_cast<int64_t*>(parents.data_ptr());
    p.scores = static_cast<float*>(scores.data_ptr());
    p.out_prefix = optional_ptr<int64_t>(prefix);
    p.token_start = token_start;
    p.codebook_size = codes;
    const TrieWorkspace layout(num_requests, tokens.size(0), codes, max_degree, Depth == 0);
    CHECK_HOST(scratch.size(0) == layout.words);
    auto* base = static_cast<uint64_t*>(scratch.data_ptr());
    p.state = reinterpret_cast<int32_t*>(base);
    p.winners = base + layout.winners;
    p.keys = base + layout.keys;
    if constexpr (Depth == 0) {
      p.vocab_size = static_cast<int32_t>(logits.size(1));
      p.max_degree = max_degree;
      p.mask = optional_ptr<uint8_t>(index);
      p.partial = reinterpret_cast<float*>(base + layout.extra);
    } else {
      p.stats = optional_ptr<float2>(stats);
      p.tiles_per_row = static_cast<int32_t>(stats.value().size(1));
      p.ptr = static_cast<const int32_t*>(ptr.data_ptr());
      p.rank = optional_ptr<int32_t>(index);
      p.req_to_token = optional_ptr<int32_t>(kv);
      p.old_kv = optional_ptr<int32_t>(old_kv);
      p.new_kv = optional_ptr<int32_t>(new_kv);
      p.kv_pitch = kv.has_value() ? kv.value().size(1) : 0;
      p.key_stride = layout.key_stride;
      p.raw = reinterpret_cast<uint32_t*>(base + layout.extra);
      p.raw_winners = p.raw + (layout.extra - layout.keys);
      if constexpr (!Table) {
        // Inline requests have equal widths. Batch rows only when CTAs have
        // multiple parents, at most two warp loads each, and only row 0 pads.
        const int64_t width = p.records[0].width;
        if (width > blocks && width <= codes && max_degree <= width && max_degree <= 64) {
          return MultiRowLauncher::launch(p, logits.device(), blocks, num_requests);
        }
      }
    }
    Launcher::launch(p, logits.device(), blocks, Table && Depth > 0 ? 1 : num_requests);
  }
};
}  // namespace sglang::beam
