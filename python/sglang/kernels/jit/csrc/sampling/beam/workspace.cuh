// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::beam {

// CUDA execution.
constexpr int THREADS_PER_CTA = 256;
constexpr int WARPS_PER_CTA = THREADS_PER_CTA / 32;

// Each 32-bit half of a packed key consumes three radix digits (11, 11, 10 bits).
constexpr int RADIX_PASSES_PER_32_BITS = 3;
constexpr int RADIX_PASSES_PER_64_BITS = 2 * RADIX_PASSES_PER_32_BITS;
constexpr int RADIX_DIGIT_BITS = (32 + RADIX_PASSES_PER_32_BITS - 1) / RADIX_PASSES_PER_32_BITS;
constexpr int RADIX_BINS = 1 << RADIX_DIGIT_BITS;
constexpr int MAX_WINNERS = RADIX_BINS;  // The parent tie-break pass needs one bin per parent.

// scan_scratch per CTA (int32 indices, descending digit scan).
// | 0..7 warp totals | 8 cutoff digit | 9 remaining_k | 10 cutoff_bin_count |
// Each warp sums 256 bin counts. The cutoff digit selects the bin containing the kth candidate.
// remaining_k is the 1-based rank in that bin. cutoff_bin_count is its size.
constexpr int AUX_CUTOFF_DIGIT = WARPS_PER_CTA;
constexpr int AUX_REMAINING_K = AUX_CUTOFF_DIGIT + 1;
constexpr int AUX_CUTOFF_BIN_COUNT = AUX_REMAINING_K + 1;
constexpr int CTA_AUX_I32_COUNT = AUX_CUTOFF_BIN_COUNT + 1;

// selection_state per BeamGroup (int32 indices).
// | 0 candidate_count | 1 winner_count | 2..12289 histograms[6][2048] | 12290 next_request | 12291 barrier_arrivals |
// Decode counts candidates including padding. Radix selection counts reserved slots for retained candidates.
// Logit passes reuse histogram rows. Barrier arrivals accumulate across rounds within each group.
// Device-table decode shares BeamGroup 0's next_request counter when groups outnumber CTAs.
constexpr int STATE_CANDIDATE_COUNT = 0;
constexpr int STATE_WINNER_COUNT = STATE_CANDIDATE_COUNT + 1;
constexpr int STATE_HISTOGRAMS = STATE_WINNER_COUNT + 1;
constexpr int STATE_NEXT_REQUEST = STATE_HISTOGRAMS + RADIX_PASSES_PER_64_BITS * RADIX_BINS;
constexpr int STATE_BARRIER_ARRIVALS = STATE_NEXT_REQUEST + 1;
constexpr int RADIX_STATE_I32_COUNT = STATE_BARRIER_ARRIVALS + 1;
static_assert(RADIX_STATE_I32_COUNT % 2 == 0);
constexpr int RADIX_STATE_U64_COUNT = RADIX_STATE_I32_COUNT / 2;

// One contiguous global buffer per launch. Inactive tail pointers are null.
// Inputs, outputs and D1 KV snapshots are separate.
// All stages    | selection_state | winner_score_keys | candidate_score_keys |
// D0 tail       | lse_partials |
// D1/D2 tail    | candidate_logit_keys | winner_logit_keys | optional 4 B pad |
// For candidate_count <= MAX_WINNERS, D0 skips radix selection and fills winner_score_keys directly.
//
// Packed score keys   high 32 bits                   low 32 bits
// D0    (prefill)   | sortable(logit)              | ~child_code |
// D1/D2 (decode)    | sortable(cumulative_score)   | ~flat_id    |
// flat_id = parent_id * codebook_size + child_code. Logit keys break score ties within a parent.
//
// G = num_beam_groups, M = MAX_WINNERS, K = candidate_capacity.
// K = G * codebook_size at D0 or total_beam_width * candidate_slots_per_beam at D1/D2.
struct TrieWorkspaceView {
  int32_t* selection_state;        // [G, RADIX_STATE_I32_COUNT]
  uint64_t* winner_score_keys;     // [G, M] unsorted keys awaiting exact ranking
  uint64_t* candidate_score_keys;  // [K] unused on the direct D0 path
  float* lse_partials;             // [G, 2, THREADS_PER_CTA] D0 per group | CTA maxima | shifted exp sums |
  uint32_t* candidate_logit_keys;  // [K] sortable(logit) in candidate slot order
  uint32_t* winner_logit_keys;     // [G, M] logit keys in retained slot order
};

struct TrieWorkspaceLayout {
  // Decode pads up to ceil(W / C) parents to min(W, C) slots for beam width W and codebook size C.
  // Padding costs < 2 * W extra slots per group. Parent spans vary in length.
  int32_t candidate_slots_per_beam;  // Amortized capacity per beam.
  int64_t candidate_capacity;        // Total reserved slots. Each group tracks its live candidate_count.

  // selection_state starts at base. winner_logit_keys follows candidate_logit_keys without padding.
  int64_t winner_score_keys_offset_u64;
  int64_t candidate_score_keys_offset_u64;
  int64_t lse_partials_offset_u64;          // D0 only, zero on decode.
  int64_t candidate_logit_keys_offset_u64;  // Decode only, zero at D0.

  int64_t workspace_size_u64;

  constexpr TrieWorkspaceLayout(
      int64_t num_beam_groups, int64_t total_beam_width, int32_t codebook_size, int32_t max_degree, bool is_prefill)
      : candidate_slots_per_beam(is_prefill || codebook_size < max_degree + 2 ? codebook_size : max_degree + 2),
        candidate_capacity((is_prefill ? num_beam_groups : total_beam_width) * candidate_slots_per_beam),
        winner_score_keys_offset_u64(num_beam_groups * RADIX_STATE_U64_COUNT),
        candidate_score_keys_offset_u64(winner_score_keys_offset_u64 + num_beam_groups * MAX_WINNERS),
        lse_partials_offset_u64(is_prefill ? candidate_score_keys_offset_u64 + candidate_capacity : 0),
        candidate_logit_keys_offset_u64(is_prefill ? 0 : candidate_score_keys_offset_u64 + candidate_capacity),
        workspace_size_u64(
            is_prefill
                ? lse_partials_offset_u64 + num_beam_groups * THREADS_PER_CTA
                : candidate_logit_keys_offset_u64 + (candidate_capacity + num_beam_groups * MAX_WINNERS + 1) / 2) {}

  // Offsets and size count uint64_t elements. Each view uses its own element type.
  // For odd K, the last candidate and first winner logit keys share one uint64_t.
  TrieWorkspaceView view(uint64_t* base) const {
    TrieWorkspaceView ws;
    ws.selection_state = reinterpret_cast<int32_t*>(base);
    ws.winner_score_keys = base + winner_score_keys_offset_u64;
    ws.candidate_score_keys = base + candidate_score_keys_offset_u64;
    ws.lse_partials = lse_partials_offset_u64 ? reinterpret_cast<float*>(base + lse_partials_offset_u64) : nullptr;
    ws.candidate_logit_keys =
        candidate_logit_keys_offset_u64 ? reinterpret_cast<uint32_t*>(base + candidate_logit_keys_offset_u64) : nullptr;
    ws.winner_logit_keys = ws.candidate_logit_keys ? ws.candidate_logit_keys + candidate_capacity : nullptr;
    return ws;
  }
};

// Per CTA, the histogram and cached winner score keys overlap.
// | union | warp_scratch (64 B) | scan_scratch (44 B) | padding_code_or_offset (4 B) |
//
// Path                            CacheWinners  Union    Winner score keys during ranking
// D0    prefill                   true          16 KiB   shared memory
// D1/D2 CTAPerRow, device table   true          16 KiB   shared memory
// D1/D2 CTAPerRow, inline         true          16 KiB   global memory (cache reserved but unused)
// D1/D2 WarpPerRow, inline        false          8 KiB   global memory
//
// WarpPerRow reduces via warp_partials[8][8] and broadcasts offsets via warp shuffles.
// trie.cuh allocates warp_partials and next_request_idx outside this struct.
template <bool CacheWinners>
struct TrieSharedStorage {
  union {
    int32_t cta_histogram[RADIX_BINS];                                  // [RADIX_BINS] per-pass histogram
    uint64_t cached_winner_score_keys[CacheWinners ? MAX_WINNERS : 1];  // Score keys only.
  };
  float warp_scratch[2 * WARPS_PER_CTA];    // D0 uses [0..7], then [0] for LSE. CTAPerRow decode uses 8 LSE pairs.
  int32_t scan_scratch[CTA_AUX_I32_COUNT];  // Warp totals and cutoff fields.
  int32_t padding_code_or_offset;           // D0 padding code or CTAPerRow candidate offset.
};

}  // namespace sglang::beam
