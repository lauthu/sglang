// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "workspace.cuh"
#include <type_traits>

namespace sglang::beam {

constexpr int MAX_INLINE_BEAM_GROUPS = 8;

// BeamProjection.segment_args packs one record per BeamGroup, one int64 per field (* = device address).
// D0    [0..3] | parent_scores* | leader_row     | beam_width | output_offset |
// D1/D2 [0..3] | prefix_codes*  | parent_scores* | kv_rows*   | beam_width    |
//       [4..7] | leader_row     | tail_start_row | kv_start   | output_offset |
// Pointers borrow contiguous row-major storage. Only explicitly optional views may be null.
//
// At D0 the only BeamRow is the root. On decode, BeamRow b is parent b. Its physical row in both
// logits and tile_stats is leader_row for b = 0 or tail_start_row + b - 1 for b > 0.
// Example with beam widths 3 for A and 2 for B
//   Physical rows   | A0 B0 | A1 A2 B1 |   leaders followed by tails
//   Output slots    | 0  1  2 | 3  4 |     ranks within A, then ranks within B
//   (leader_row, tail_start_row, output_offset) = (0, 2, 0) for A and (1, 4, 3) for B.
// output_offset counts preceding beams in this launch. total_beam_width sums all group widths.
struct TrieDecodeBeamGroup {
  const int64_t* prefix_codes;  // [beam_width, depth] local codes before appending this step
  const float* parent_scores;   // [beam_width] cumulative log probabilities
  const int64_t* kv_rows;       // [beam_width] row IDs in req_to_token on D1, null on D2
  int64_t beam_width, leader_row, tail_start_row;
  int64_t kv_start;  // Column of the single D1 slot to remap.
  int64_t output_offset;
};

struct TriePrefillBeamGroup {
  const float* parent_scores;  // [1] root score
  int64_t leader_row, beam_width, output_offset;
};

static_assert(sizeof(TrieDecodeBeamGroup) == 8 * sizeof(int64_t));
static_assert(sizeof(TriePrefillBeamGroup) == 4 * sizeof(int64_t));

// G = num_beam_groups, X = gridDim.x. Inline mode passes up to MAX_INLINE_BEAM_GROUPS records by value.
// Storage                Layout in int64 elements (see schedule.cuh for CTA assignment)
// Inline, all depths     | G records of 4 or 8 fields each |
// Device table, D0       | G * 4 fields |
// Device table, D1/D2    | G * 8 fields | min(G, X) + 1 CTA boundaries |
// A non-null beam_group_table selects the device table. Keep the table and all referenced buffers valid
// through kernel completion on every launch and graph replay.
template <typename BeamGroup>
struct BeamGroups {
  BeamGroup inline_beam_groups[MAX_INLINE_BEAM_GROUPS];
  const BeamGroup* beam_group_table;  // [G] records plus optional CTA boundaries, null for inline
  int32_t num_beam_groups;
  SGL_DEVICE const BeamGroup& beam_group(int i) const {
    return beam_group_table ? beam_group_table[i] : inline_beam_groups[i];
  }
  // Decode table only. Offsets partition [0, X) among the first min(G, X) BeamGroups.
  SGL_DEVICE const int64_t* cta_group_offsets() const {
    return reinterpret_cast<const int64_t*>(beam_group_table + num_beam_groups);
  }
};

// Each group writes its parallel outputs at output_offset + rank.
struct Output {
  int64_t* tokens;   // [total_beam_width] vocabulary IDs
  int64_t* parents;  // [total_beam_width] group-local parent IDs
  float* scores;     // [total_beam_width] cumulative log probabilities
};

// K = TrieWorkspaceLayout::candidate_capacity, C = codebook_size. Vocabulary ID = token_start + child_code.
struct TrieOutput : Output {
  int64_t* out_prefix;             // [total_beam_width, depth + 1] local codes, null on the final step
  int32_t* selection_state;        // [num_beam_groups, RADIX_STATE_I32_COUNT]
  uint64_t* winner_score_keys;     // [num_beam_groups, MAX_WINNERS]
  uint64_t* candidate_score_keys;  // [K] packed candidates
  const float* logits;             // [num_rows, vocab_size] at D0, [num_rows, C] on decode
  const int32_t* children;         // [C] at D0, [num_edges] sorted within each decode row, may be null if empty
  int32_t codebook_size, token_start;
};

// D1/D2 use children[child_offsets[row] .. child_offsets[row + 1]). Dense tables have
// C^depth parent rows. Sparse D2 has one empty sentinel row followed by
// one row per stored prefix. KV inputs and outputs are null on D2.
struct TrieDecodeParams : BeamGroups<TrieDecodeBeamGroup>, TrieOutput {
  const float2* tile_stats;           // [num_rows, tiles_per_row] K1 (tile_peak, shifted_sum) pairs, one per int64
  const int32_t* child_offsets;       // [num_parent_rows + 1] offsets in child elements
  const int32_t* prefix_rank_bitmap;  // [ceil(C*C/32), 2] (base rank, bitmap) per 32 AB prefixes, null for dense
  int32_t* req_to_token;              // [num_req_slots, kv_pitch] D1 token slots
  int32_t* old_kv;                    // [total_beam_width, 1] D1 snapshot
  int32_t* new_kv;                    // [total_beam_width, 1] D1 remap
  uint32_t* candidate_logit_keys;     // [K] sortable logit bits in candidate slot order
  uint32_t* winner_logit_keys;        // [num_beam_groups, MAX_WINNERS] sortable logit bits in winner slot order
  int64_t kv_pitch;                   // req_to_token row stride in int32 elements.
  int32_t candidate_slots_per_beam, tiles_per_row;
};

// At D0, children[0..max_degree) holds all valid root codes. The remaining entries are masked codes for padding.
struct TriePrefillParams : BeamGroups<TriePrefillBeamGroup>, TrieOutput {
  const uint8_t* mask;  // [1, C] root membership, indexed by code
  float* lse_partials;  // [num_beam_groups, 2, THREADS_PER_CTA] maxima then shifted sums
  int32_t vocab_size, max_degree;
};

}  // namespace sglang::beam
