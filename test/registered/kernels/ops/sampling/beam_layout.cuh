// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included after sampling/beam/params.cuh by the layout test only.
#include <cstddef>
#include <sgl_kernel/tensor.h>

namespace sglang::beam {

static_assert(offsetof(TriePrefillBeamGroup, parent_scores) ==
              0 * sizeof(int64_t));
static_assert(offsetof(TriePrefillBeamGroup, leader_row) ==
              1 * sizeof(int64_t));
static_assert(offsetof(TriePrefillBeamGroup, beam_width) ==
              2 * sizeof(int64_t));
static_assert(offsetof(TriePrefillBeamGroup, output_offset) ==
              3 * sizeof(int64_t));

static_assert(offsetof(TrieDecodeBeamGroup, prefix_codes) ==
              0 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeBeamGroup, parent_scores) ==
              1 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeBeamGroup, kv_rows) == 2 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeBeamGroup, beam_width) == 3 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeBeamGroup, leader_row) == 4 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeBeamGroup, tail_start_row) ==
              5 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeBeamGroup, kv_start) == 6 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeBeamGroup, output_offset) ==
              7 * sizeof(int64_t));

// Each group state ends with one int32 of padding and the cumulative barrier.
static_assert(CTA_AUX_I32_COUNT == 11);
static_assert(RADIX_STATE_I32_COUNT == 12292);
static_assert(STATE_BARRIER_ARRIVALS ==
              STATE_HISTOGRAMS + RADIX_PASSES_PER_64_BITS * RADIX_BINS + 1);
static_assert(STATE_BARRIER_ARRIVALS == RADIX_STATE_I32_COUNT - 1);

// The CTA reuses its histogram storage for cached winner score keys.
constexpr size_t histogram_bytes = RADIX_BINS * sizeof(int32_t);
constexpr size_t auxiliary_bytes = CTA_AUX_I32_COUNT * sizeof(int32_t);
constexpr size_t warp_bytes = WARPS_PER_CTA * sizeof(float);
constexpr size_t trie_tail_bytes =
    2 * warp_bytes + auxiliary_bytes + sizeof(int32_t);
static_assert(sizeof(TrieSharedStorage<false>) ==
              histogram_bytes + trie_tail_bytes);
static_assert(sizeof(TrieSharedStorage<true>) ==
              MAX_WINNERS * sizeof(uint64_t) + trie_tail_bytes);
inline bool check_constants(int inline_beam_groups, int threads,
                            int passes_per_64_bits, int bins, int max_winners,
                            int state_i32_count) {
  return MAX_INLINE_BEAM_GROUPS == inline_beam_groups &&
         THREADS_PER_CTA == threads &&
         RADIX_PASSES_PER_64_BITS == passes_per_64_bits && RADIX_BINS == bins &&
         MAX_WINNERS == max_winners && RADIX_STATE_I32_COUNT == state_i32_count;
}

// Walk the typed views in allocation order. Only the very end may round up
// to 64 bits, even when candidate_logit_keys has an odd number of entries.
// This host probe never dereferences device memory.
struct PackedRegions {
  uintptr_t begin, next;

  // Borrow the device address of base[workspace_size_u64].
  explicit PackedRegions(const uint64_t *base)
      : begin(reinterpret_cast<uintptr_t>(base)), next(begin) {}

  // Each required view ptr[count] aliases the next contiguous region of T.
  template <typename T> void expect(const T *ptr, int64_t count) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) == next)
        << "Expected region at byte " << next - begin << ", got "
        << reinterpret_cast<uintptr_t>(ptr) - begin;
    next += count * sizeof(T);
  }

  int64_t workspace_size_u64() const {
    return (next - begin + sizeof(uint64_t) - 1) / sizeof(uint64_t);
  }
};

// Check the entire launch, including the boundary between the two uint32_t
// arrays.
inline int64_t trie_workspace_size_u64(tvm::ffi::TensorView scratch,
                                       int num_beam_groups,
                                       int total_beam_width, int codebook_size,
                                       int max_degree, bool is_prefill,
                                       int64_t candidate_capacity) {
  const TrieWorkspaceLayout layout(num_beam_groups, total_beam_width,
                                   codebook_size, max_degree, is_prefill);
  CHECK_HOST(layout.workspace_size_u64 == scratch.size(0));
  CHECK_HOST(layout.candidate_capacity == candidate_capacity);
  auto *base =
      static_cast<uint64_t *>(scratch.data_ptr()); // [workspace_size_u64]
  const auto view = layout.view(base);
  PackedRegions regions(base);
  regions.expect(view.selection_state, num_beam_groups * RADIX_STATE_I32_COUNT);
  regions.expect(view.winner_score_keys, num_beam_groups * MAX_WINNERS);
  regions.expect(view.candidate_score_keys, candidate_capacity);
  if (is_prefill) {
    CHECK_HOST(!view.candidate_logit_keys && !view.winner_logit_keys);
    regions.expect(view.lse_partials, num_beam_groups * 2 * THREADS_PER_CTA);
  } else {
    CHECK_HOST(!view.lse_partials);
    regions.expect(view.candidate_logit_keys, candidate_capacity);
    regions.expect(view.winner_logit_keys, num_beam_groups * MAX_WINNERS);
  }
  return regions.workspace_size_u64();
}

} // namespace sglang::beam
