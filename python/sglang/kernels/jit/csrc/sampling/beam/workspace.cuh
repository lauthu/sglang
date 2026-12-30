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

// CTA-local int32 scratch starts with one sum per warp.
constexpr int AUX_CUTOFF_DIGIT = WARPS_PER_CTA;
constexpr int AUX_REMAINING_K = AUX_CUTOFF_DIGIT + 1;
constexpr int AUX_CUTOFF_BIN_COUNT = AUX_REMAINING_K + 1;
constexpr int CTA_AUX_I32_COUNT = AUX_CUTOFF_BIN_COUNT + 1;

// Global state for one request and selection round, in int32 elements.
// | candidates | winners | histograms[passes][bins] | queue | arrivals |
// The first two slots count compacted candidates and reserved winner slots.
// Each pass owns RADIX_BINS entries. Logit tie breaks may recycle a histogram
// after clearing it and synchronizing the request. The grid shares only
// request zero's queue counter. Arrivals accumulate until this round ends.
constexpr int STATE_CANDIDATE_COUNT = 0;
constexpr int STATE_WINNER_COUNT = STATE_CANDIDATE_COUNT + 1;
constexpr int STATE_HISTOGRAMS = STATE_WINNER_COUNT + 1;
constexpr int STATE_NEXT_REQUEST = STATE_HISTOGRAMS + RADIX_PASSES_PER_64_BITS * RADIX_BINS;
constexpr int STATE_BARRIER_ARRIVALS = STATE_NEXT_REQUEST + 1;
constexpr int RADIX_STATE_I32_COUNT = STATE_BARRIER_ARRIVALS + 1;
static_assert(RADIX_STATE_I32_COUNT % 2 == 0);
constexpr int RADIX_STATE_U64_COUNT = RADIX_STATE_I32_COUNT / 2;

// Python allocates one contiguous int64 scratch tensor per launch. The views
// below borrow global memory until the kernel completes on the launch stream.
// Inputs (logits and K1 stats), packed outputs and KV snapshots live separately.
// All layout offsets and workspace_size_u64 count uint64_t elements.
// After a cast, pointer increments count elements of the new type.
// Views are contiguous, row-major and non-null unless marked otherwise.

// R = num_requests, W = total_beam_width, M = MAX_WINNERS, K = candidate_capacity.
// Each request owns one state row and one unsorted winner row.
//
// D0    | selection_state | winner_score_keys | candidate_score_keys | lse_partials
// D1/D2 | selection_state | winner_score_keys | candidate_score_keys | candidate_logit_keys | winner_logit_keys | pad?
//
// The high 32 bits of both score key arrays hold sortable(logit) at D0
// and sortable(cumulative_score) at D1/D2. The low bits hold ~child_code
// and ~flat_id, respectively. Decode also saves sortable(logit) per slot.
//
// D0 reserves K = R * codebook_size. Decode reserves K = W * candidate_slots_per_beam.
// The two uint32_t logit key arrays share one final rounding to 64 bits.
// winner_logit_keys may start in the upper half of a uint64_t.
struct TrieWorkspaceView {
  int32_t* selection_state;        // [R, RADIX_STATE_I32_COUNT]
  uint64_t* winner_score_keys;     // [R, M] cutoff survivors awaiting exact ranking
  uint64_t* candidate_score_keys;  // [K] packed keys, compacted per request on decode
  float* lse_partials;             // [R, 2, THREADS_PER_CTA] D0 only, else null
  uint32_t* candidate_logit_keys;  // [K] sortable logit bits on decode, else null
  uint32_t* winner_logit_keys;     // [R, M] decode only, else null
};

struct TrieWorkspaceLayout {
  // For a request of beam_width B and codebook_size C, each parent has at most max_degree children.
  // The first ceil(B / C) parents can pad up to min(B, C) slots each,
  // adding fewer than 2 * B slots. atomicAdd assigns compact spans with variable offsets.
  int32_t candidate_slots_per_beam;  // Amortized capacity per beam.
  int64_t candidate_capacity;        // Total reserved slots. Each request tracks its live candidate_count.

  // selection_state starts at base. winner_logit_keys follows candidate_logit_keys without padding.
  int64_t winner_score_keys_offset_u64;
  int64_t candidate_score_keys_offset_u64;
  int64_t lse_partials_offset_u64;          // D0 only, zero on decode.
  int64_t candidate_logit_keys_offset_u64;  // Decode only, zero at D0.

  int64_t workspace_size_u64;

  constexpr TrieWorkspaceLayout(
      int64_t num_requests, int64_t total_beam_width, int32_t codebook_size, int32_t max_degree, bool is_prefill)
      : candidate_slots_per_beam(is_prefill || codebook_size < max_degree + 2 ? codebook_size : max_degree + 2),
        candidate_capacity((is_prefill ? num_requests : total_beam_width) * candidate_slots_per_beam),
        winner_score_keys_offset_u64(num_requests * RADIX_STATE_U64_COUNT),
        candidate_score_keys_offset_u64(winner_score_keys_offset_u64 + num_requests * MAX_WINNERS),
        lse_partials_offset_u64(is_prefill ? candidate_score_keys_offset_u64 + candidate_capacity : 0),
        candidate_logit_keys_offset_u64(is_prefill ? 0 : candidate_score_keys_offset_u64 + candidate_capacity),
        workspace_size_u64(
            is_prefill ? lse_partials_offset_u64 + num_requests * THREADS_PER_CTA
                       : candidate_logit_keys_offset_u64 + (candidate_capacity + num_requests * MAX_WINNERS + 1) / 2) {}

  // base[workspace_size_u64] spans the launch. Bind only the active tail.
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

// Static shared memory per CTA. D0 and table-based decode reuse the histogram
// for winner score keys after the cutoff barrier. Inline single-row decode leaves
// the cache unused. Multi-row reductions and the queue broadcast have separate
// storage in trie.cuh.
template <bool CacheWinners>
struct TrieSharedStorage {
  union {
    int32_t cta_histogram[RADIX_BINS];                                  // [RADIX_BINS] per-pass histogram
    uint64_t cached_winner_score_keys[CacheWinners ? MAX_WINNERS : 1];  // Cache for exact ranking
  };
  float warp_scratch[2 * WARPS_PER_CTA];    // [WARPS_PER_CTA, 2] decode pairs, D0 uses the first WARPS_PER_CTA scalars
  int32_t scan_scratch[CTA_AUX_I32_COUNT];  // Warp sums and cutoff fields
  int32_t padding_code_or_offset;           // D0 padding code or decode write offset in candidate slots.
};

}  // namespace sglang::beam
