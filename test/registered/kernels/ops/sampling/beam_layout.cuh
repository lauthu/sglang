// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included after sampling/beam/vocab.cuh by the layout test only.
#include <cstddef>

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

inline bool check_constants(int inline_requests, int threads, int passes,
                            int bins, int winners, int state_ints) {
  return MAX_INLINE_REQUESTS == inline_requests && THREADS_PER_CTA == threads &&
         RADIX_PASSES_PER_KEY == passes && RADIX_BINS == bins &&
         MAX_WINNERS == winners && RADIX_STATE_INTS == state_ints;
}

inline int64_t trie_words(int num_requests, int width, int codes, int degree,
                          bool first) {
  return TrieWorkspace(num_requests, width, codes, degree, first).words;
}

inline int64_t vocab_words(int vocab, int width, int target, bool first) {
  return VocabWorkspace(vocab, width, target, first).words;
}

} // namespace sglang::beam
