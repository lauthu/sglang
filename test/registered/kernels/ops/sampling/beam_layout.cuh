// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included after sampling/beam/params.cuh by the layout test only.
#include <cstddef>
#include <sgl_kernel/tensor.h>

namespace sglang::beam {

static_assert(offsetof(TriePrefillRequest, prior) == 0 * sizeof(int64_t));
static_assert(offsetof(TriePrefillRequest, leader) == 1 * sizeof(int64_t));
static_assert(offsetof(TriePrefillRequest, width) == 2 * sizeof(int64_t));
static_assert(offsetof(TriePrefillRequest, offset) == 3 * sizeof(int64_t));

static_assert(offsetof(TrieDecodeRequest, prefix) == 0 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeRequest, prior) == 1 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeRequest, kv_rows) == 2 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeRequest, width) == 3 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeRequest, leader) == 4 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeRequest, tail) == 5 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeRequest, kv_start) == 6 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeRequest, offset) == 7 * sizeof(int64_t));

static_assert(offsetof(VocabRequest, width) == 0 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, leader) == 1 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, tail) == 2 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, stop_count) == 3 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, stops) == 4 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, prior) == 5 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, kv_rows) == 6 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, table) == 7 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, scratch_offset) == 8 * sizeof(int64_t));
static_assert(offsetof(VocabRequest, offset) == 9 * sizeof(int64_t));

// Keep the original per-CTA and per-round footprints, including the queue
// slot and the cumulative barrier at the end of every state.
static_assert(CTA_AUX_INTS == 11);
static_assert(RADIX_STATE_INTS == 12292);
static_assert(STATE_BARRIER_ARRIVALS == RADIX_STATE_INTS - 1);

// Trie overlays the ordering keys on the histogram. Native scalar-load
// partials are separate from the storage shared by all vector widths.
constexpr size_t histogram_bytes = RADIX_BINS * sizeof(int32_t);
constexpr size_t auxiliary_bytes = CTA_AUX_INTS * sizeof(int32_t);
constexpr size_t warp_bytes = WARPS_PER_CTA * sizeof(float);
constexpr size_t trie_tail_bytes =
    2 * warp_bytes + auxiliary_bytes + sizeof(int32_t);
static_assert(sizeof(TrieSharedStorage<false>) ==
              histogram_bytes + trie_tail_bytes);
static_assert(sizeof(TrieSharedStorage<true>) ==
              MAX_WINNERS * sizeof(uint64_t) + trie_tail_bytes);
static_assert(sizeof(VocabSharedStorage::Histogram) == histogram_bytes);
static_assert(sizeof(VocabSharedStorage::Aux) == auxiliary_bytes);
static_assert(sizeof(VocabSharedStorage::Warp) == warp_bytes);
static_assert(sizeof(VocabSharedStorage::Partial<1>) ==
              NATIVE_ITEMS * WARPS_PER_CTA * sizeof(uint32_t));
static_assert(sizeof(VocabSharedStorage::Partial<4>) == sizeof(uint32_t));
static_assert(sizeof(VocabSharedStorage::Partial<8>) == sizeof(uint32_t));

inline bool check_constants(int inline_requests, int threads, int passes,
                            int bins, int winners, int state_ints) {
  return MAX_INLINE_REQUESTS == inline_requests && THREADS_PER_CTA == threads &&
         RADIX_PASSES_PER_KEY == passes && RADIX_BINS == bins &&
         MAX_WINNERS == winners && RADIX_STATE_INTS == state_ints;
}

// Walk the actual typed pointers in allocation order. Only the very end
// may round up to a word, even when an odd number of uint32 keys precedes
// the raw winners. No device memory is dereferenced by this host probe.
struct PackedRegions {
  uintptr_t begin, next;

  // Borrow the address of the contiguous device buffer base[total_words].
  explicit PackedRegions(const uint64_t *base)
      : begin(reinterpret_cast<uintptr_t>(base)), next(begin) {}

  // Each required view ptr[count] aliases the next contiguous region of T.
  template <typename T> void expect(const T *ptr, int64_t count) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) == next)
        << "Expected region at byte " << next - begin << ", got "
        << reinterpret_cast<uintptr_t>(ptr) - begin;
    next += count * sizeof(T);
  }

  int64_t words() const {
    return (next - begin + sizeof(uint64_t) - 1) / sizeof(uint64_t);
  }
};

// The caller supplies int64 scratch[total_words] for all requests. The
// width is their total beam count. Expect slots keys across the D0 rows
// or compact D1/D2 rows, with no extra padding between 32-bit arrays.
inline int64_t trie_words(tvm::ffi::TensorView scratch, int num_requests,
                          int width, int codes, int degree, bool first,
                          int64_t slots) {
  const TrieWorkspaceLayout layout(num_requests, width, codes, degree, first);
  CHECK_HOST(layout.total_words == scratch.size(0));
  CHECK_HOST(layout.candidate_slots == slots);
  auto *base = static_cast<uint64_t *>(scratch.data_ptr()); // [total_words]
  const auto view = layout.view(base);
  PackedRegions regions(base);
  regions.expect(view.state, num_requests * RADIX_STATE_INTS);
  regions.expect(view.winners, num_requests * MAX_WINNERS);
  regions.expect(view.keys, slots);
  if (first) {
    CHECK_HOST(!view.raw && !view.raw_winners);
    regions.expect(view.partial, num_requests * 2 * THREADS_PER_CTA);
  } else {
    CHECK_HOST(!view.partial);
    regions.expect(view.raw, slots);
    regions.expect(view.raw_winners, num_requests * MAX_WINNERS);
  }
  return regions.words();
}

// The caller supplies int64 scratch[total_words] for one request. Expect
// slots keys for the larger round and tasks FP32 normalization pairs.
inline int64_t vocab_words(tvm::ffi::TensorView scratch, int vocab, int width,
                           int target, bool first, int slots, int tasks) {
  const VocabWorkspaceLayout layout(vocab, width, target, first);
  CHECK_HOST(layout.total_words == scratch.size(0));
  CHECK_HOST(layout.candidate_slots == slots);
  auto *base = static_cast<uint64_t *>(scratch.data_ptr()); // [total_words]
  const auto view = layout.view(base);
  PackedRegions regions(base);
  regions.expect(view.keys, slots);
  regions.expect(view.winners, MAX_WINNERS);
  regions.expect(view.norms, tasks);
  regions.expect(view.tile_state, RADIX_STATE_INTS);
  regions.expect(view.token_state(), RADIX_STATE_INTS);
  if (first) {
    CHECK_HOST(!view.raw && !view.raw_winners);
  } else {
    regions.expect(view.raw, slots);
    regions.expect(view.raw_winners, MAX_WINNERS);
  }
  return regions.words();
}

} // namespace sglang::beam
