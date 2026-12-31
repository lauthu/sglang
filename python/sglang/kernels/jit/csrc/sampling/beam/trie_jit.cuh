// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "launch.cuh"
#include "trie.cuh"

namespace sglang::beam {

// Inline decode has uniform widths. WarpPerRow batches up to WARPS_PER_CTA rows per iteration.
// Each warp generates valid children for one row in at most two passes. Only parent 0 may need padding.
inline bool should_use_warp_per_row(const TrieDecodeParams& p, int32_t grid_x_ctas, int32_t max_degree) {
  if (p.beam_group_table != nullptr) return false;
  const int64_t beam_width = p.inline_beam_groups[0].beam_width;
  return beam_width > grid_x_ctas && beam_width <= p.codebook_size && max_degree <= beam_width && max_degree <= 64;
}

// JIT specializations exported by mega/jit.py.
// Depth  Sparse  Kernel         Projection input            Parent lookup
// D0     false   trie_prefill   Full-vocabulary logits      Root
// D1     false   trie_decode    SID logits + K1 tile stats  A
// D2     false   trie_decode    SID logits + K1 tile stats  A * codebook_size + B
// D2     true    trie_decode    SID logits + K1 tile stats  Rank and bitmap for (A, B)
template <int Depth, bool Sparse>
struct Trie {
  static constexpr auto kernel = [] {
    if constexpr (Depth == 0)
      return trie_prefill;
    else
      return trie_decode<(Depth == 2), Sparse, false>;
  }();
  using Launcher = Cooperative<kernel>;
  using WarpPerRowLauncher = Cooperative<trie_decode<(Depth == 2), Sparse, true>>;

  static int32_t capacity(int32_t device, bool use_beam_group_table) {
    const int resident_ctas = Launcher::capacity(device);
    if constexpr (Depth == 0) {
      // D0 emits a maximum and a shifted sum per CTA. Cap the grid to
      // preserve FP32 summation order even when more CTAs could fit.
      const int reference_ctas_per_sm = use_beam_group_table || host::runtime::get_cc_major(device) == 12 ? 5 : 4;
      return std::min(resident_ctas, reference_ctas_per_sm * static_cast<int>(host::runtime::get_sm_count(device)));
    } else {
      // Inline decode chooses CTAPerRow or WarpPerRow after sizing the grid, so both must fit.
      return use_beam_group_table ? resident_ctas : std::min(resident_ctas, WarpPerRowLauncher::capacity(device));
    }
  }

  // The caller supplies contiguous tensors for the selected depth. Unused optional views bind to null.
  // G = num_beam_groups, R = physical rows. See params.cuh for records and schedule.cuh for CTA assignment.
  static void
  run(Tensor logits,                        // [R, vocab_size] at D0, [R, C] on decode
      OptionalTensor tile_stats,            // [R, tiles_per_row] packed K1 pairs, required on decode
      Tensor child_offsets,                 // [num_parent_rows + 1] child offsets on decode, unused at D0
      Tensor children,                      // [C] valid then masked root codes at D0, [num_edges] child codes on decode
      OptionalTensor mask_or_rank_bitmap,   // [1, C] mask at D0, [ceil(C*C/32), 2] rank and bitmap for sparse D2
      OptionalTensor req_to_token,          // [num_req_slots, kv_pitch] request-to-token table at D1
      Tensor tokens,                        // [total_beam_width] selected vocabulary IDs
      Tensor parents,                       // [total_beam_width] group-local parent beam indices
      Tensor scores,                        // [total_beam_width] cumulative log probabilities
      OptionalTensor out_prefix,            // [total_beam_width, Depth + 1] output codes on nonfinal steps
      OptionalTensor old_kv,                // [total_beam_width, 1] D1 slots before remapping
      OptionalTensor new_kv,                // [total_beam_width, 1] D1 slots after remapping
      Tensor scratch,                       // [layout.workspace_size_u64] int64 workspace for the launch
      int32_t codebook_size,                // Codebook size C, at most 16384 at D0 and 8192 on decode
      int32_t max_degree,                   // Exact valid child count at D0, upper bound per parent on decode
      int32_t token_start,                  // Vocabulary ID of local code zero
      int32_t num_beam_groups,              // Number of BeamGroups in this launch
      int32_t grid_x_ctas,                  // CTAs per group, or total CTAs for decode with a device table
      BeamGroupRecords beam_group_records,  // [G * record_size_i64] up to 8 inline records, empty in table mode
      OptionalTensor beam_group_table       // [G * record_size_i64] plus G + 1 offsets on decode
  ) {
    using namespace host;
    auto dev = SymbolicDevice{};
    TensorMatcher({-1, -1}).with_device<kDLCUDA>(dev).with_dtype<float>().verify(logits);
    TensorMatcher({-1}).with_device<kDLCUDA>(dev).with_dtype<int64_t>().verify(scratch);
    CHECK_HOST(Depth == 0 || codebook_size <= MAX_DECODE_CODES)
        << "Trie decode requires codebook_size <= " << MAX_DECODE_CODES;
    CHECK_HOST(codebook_size > 1 && max_degree >= 0 && max_degree <= codebook_size);
    std::conditional_t<Depth == 0, TriePrefillParams, TrieDecodeParams> p{};
    const bool use_beam_group_table = beam_group_table.has_value();
    const bool flat_grid = Depth > 0 && use_beam_group_table;
    CHECK_HOST(!flat_grid || num_beam_groups <= grid_x_ctas)
        << "Device-table decode requires at least one CTA per BeamGroup";
    bind_beam_groups(p, dev, num_beam_groups, beam_group_records, beam_group_table, flat_grid);
    p.logits = static_cast<const float*>(logits.data_ptr());
    p.children = static_cast<const int32_t*>(children.data_ptr());
    p.tokens = static_cast<int64_t*>(tokens.data_ptr());
    p.parents = static_cast<int64_t*>(parents.data_ptr());
    p.scores = static_cast<float*>(scores.data_ptr());
    p.out_prefix = optional_ptr<int64_t>(out_prefix);
    p.token_start = token_start;
    p.codebook_size = codebook_size;
    const TrieWorkspaceLayout layout(num_beam_groups, tokens.size(0), codebook_size, max_degree, Depth == 0);
    CHECK_HOST(scratch.size(0) == layout.workspace_size_u64);
    // Bind typed views of the launch workspace without copying device data.
    const auto workspace = layout.view(static_cast<uint64_t*>(scratch.data_ptr()));
    p.selection_state = workspace.selection_state;
    p.winner_score_keys = workspace.winner_score_keys;
    p.candidate_score_keys = workspace.candidate_score_keys;
    if constexpr (Depth == 0) {
      p.vocab_size = static_cast<int32_t>(logits.size(1));
      p.max_degree = max_degree;
      p.mask = optional_ptr<uint8_t>(mask_or_rank_bitmap);
      p.lse_partials = workspace.lse_partials;
    } else {
      CHECK_HOST(tile_stats.has_value());
      const auto stats = tile_stats.value();
      TensorMatcher({logits.size(0), -1}).with_device(dev).with_dtype<int64_t>().verify(stats);
      CHECK_HOST(logits.size(0) > 0 && stats.size(1) > 0 && stats.size(1) <= INT32_MAX / logits.size(0));
      p.tile_stats = static_cast<const float2*>(stats.data_ptr());
      p.tiles_per_row = static_cast<int32_t>(stats.size(1));
      p.child_offsets = static_cast<const int32_t*>(child_offsets.data_ptr());
      p.prefix_rank_bitmap = optional_ptr<int32_t>(mask_or_rank_bitmap);
      p.req_to_token = optional_ptr<int32_t>(req_to_token);
      p.old_kv = optional_ptr<int32_t>(old_kv);
      p.new_kv = optional_ptr<int32_t>(new_kv);
      p.kv_pitch = req_to_token.has_value() ? req_to_token.value().size(1) : 0;
      p.candidate_slots_per_beam = layout.candidate_slots_per_beam;
      if (should_use_warp_per_row(p, grid_x_ctas, max_degree)) {
        return WarpPerRowLauncher::launch(p, logits.device(), grid_x_ctas, num_beam_groups);
      }
    }
    Launcher::launch(p, logits.device(), grid_x_ctas, flat_grid ? 1 : num_beam_groups);
  }
};
}  // namespace sglang::beam
