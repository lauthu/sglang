// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "launch.cuh"
#include "trie.cuh"

namespace sglang::beam {
// Select a depth-specific kernel and bind the validated tensor views to its workspace.
template <int Depth, bool Sparse>
struct Trie {
  static constexpr auto kernel = [] {
    if constexpr (Depth == 0)
      return trie_prefill;
    else
      return trie_decode<(Depth == 2), Sparse, false>;
  }();
  using Launcher = Cooperative<kernel>;
  using MultiRowLauncher = Cooperative<trie_decode<(Depth == 2), Sparse, true>>;

  static int32_t capacity(int32_t device, bool use_request_table) {
    const int resident = Launcher::capacity(device);
    if constexpr (Depth == 0) {
      // D0 emits a maximum and a shifted sum per CTA. Cap the grid to
      // preserve FP32 summation order even when more CTAs could fit.
      const int reference_per_sm = use_request_table || host::runtime::get_cc_major(device) == 12 ? 5 : 4;
      return std::min(resident, reference_per_sm * static_cast<int>(host::runtime::get_sm_count(device)));
    } else {
      // Only inline decode may choose MultiRow after the grid is prepared.
      return use_request_table ? resident : std::min(resident, MultiRowLauncher::capacity(device));
    }
  }

  // Host views for one launch. R = num_requests, W = total_width, C = codes.
  // All tensors are contiguous. D0 takes logits[num_rows, vocab_size] (C <= 16384),
  // children[C] and index[1, C] as the mask. ptr is unused. D1/D2 take
  // logits[num_rows, C] (C <= 8192), packed stats[num_rows, tiles_per_row],
  // ptr[num_parent_rows + 1], children[num_edges] and only sparse D2 uses
  // index[ceil(C*C/32), 2]. Only D1 has kv[num_req_slots, kv_pitch] and
  // old_kv/new_kv[W, 1]. Absent optional tensors bind to null.
  // tokens, parents and scores each have shape [W]. Nonfinal prefix is
  // [W, Depth + 1]. scratch[layout.total_words] holds only the workspace.
  // Only a decode request_table appends CTA boundaries after its R records.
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
      OptionalTensor request_table) {
    using namespace host;
    auto dev = SymbolicDevice{};
    TensorMatcher({-1, -1}).with_device<kDLCUDA>(dev).with_dtype<float>().verify(logits);
    TensorMatcher({-1}).with_device<kDLCUDA>(dev).with_dtype<int64_t>().verify(scratch);
    CHECK_HOST(codes > 1 && max_degree >= 0 && max_degree <= codes);
    std::conditional_t<Depth == 0, TriePrefillParams, TrieDecodeParams> p{};
    const bool use_request_table = request_table.has_value();
    const bool flat_grid = Depth > 0 && use_request_table;
    requests(p, num_requests, words, request_table, flat_grid ? std::min(num_requests, blocks) + 1 : 0);
    p.logits = static_cast<const float*>(logits.data_ptr());
    p.children = static_cast<const int32_t*>(children.data_ptr());
    p.tokens = static_cast<int64_t*>(tokens.data_ptr());
    p.parents = static_cast<int64_t*>(parents.data_ptr());
    p.scores = static_cast<float*>(scores.data_ptr());
    p.out_prefix = optional_ptr<int64_t>(prefix);
    p.token_start = token_start;
    p.codebook_size = codes;
    const TrieWorkspaceLayout layout(num_requests, tokens.size(0), codes, max_degree, Depth == 0);
    CHECK_HOST(scratch.size(0) == layout.total_words);
    // Bind the typed views of scratch[layout.total_words] without copying device data.
    const auto workspace = layout.view(static_cast<uint64_t*>(scratch.data_ptr()));
    p.state = workspace.state;
    p.winners = workspace.winners;
    p.keys = workspace.keys;
    if constexpr (Depth == 0) {
      p.vocab_size = static_cast<int32_t>(logits.size(1));
      p.max_degree = max_degree;
      p.mask = optional_ptr<uint8_t>(index);
      p.partial = workspace.partial;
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
      p.raw = workspace.raw;
      p.raw_winners = workspace.raw_winners;
      if (!use_request_table) {
        // Inline requests have equal widths. Batch rows only when CTAs have
        // multiple parents, at most two warp loads each, and only row 0 pads.
        const int64_t width = p.inline_requests[0].width;
        if (width > blocks && width <= codes && max_degree <= width && max_degree <= 64) {
          return MultiRowLauncher::launch(p, logits.device(), blocks, num_requests);
        }
      }
    }
    Launcher::launch(p, logits.device(), blocks, flat_grid ? 1 : num_requests);
  }
};
}  // namespace sglang::beam
