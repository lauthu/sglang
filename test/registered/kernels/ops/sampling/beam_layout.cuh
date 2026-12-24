// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included after sampling/beam/vocab.cuh by the layout test only.
#include <cstddef>

namespace sglang::beam {

static_assert(offsetof(TriePrefillGroup, prior) == 0 * sizeof(int64_t));
static_assert(offsetof(TriePrefillGroup, leader) == 1 * sizeof(int64_t));
static_assert(offsetof(TriePrefillGroup, width) == 2 * sizeof(int64_t));
static_assert(offsetof(TriePrefillGroup, offset) == 3 * sizeof(int64_t));

static_assert(offsetof(TrieDecodeGroup, prefix) == 0 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeGroup, prior) == 1 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeGroup, kv_rows) == 2 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeGroup, width) == 3 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeGroup, leader) == 4 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeGroup, tail) == 5 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeGroup, kv_start) == 6 * sizeof(int64_t));
static_assert(offsetof(TrieDecodeGroup, offset) == 7 * sizeof(int64_t));

static_assert(offsetof(VocabGroup, width) == 0 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, leader) == 1 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, tail) == 2 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, stop_count) == 3 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, stops) == 4 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, prior) == 5 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, kv_rows) == 6 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, table) == 7 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, scratch_offset) == 8 * sizeof(int64_t));
static_assert(offsetof(VocabGroup, offset) == 9 * sizeof(int64_t));

inline bool check_constants(int groups, int block, int bins, int state) {
  return INLINE_GROUPS == groups && BLOCK == block && BINS == bins &&
         STATE_SIZE == state;
}

inline int64_t trie_words(int groups, int width, int codes, int degree,
                          bool first) {
  return TrieWorkspace(groups, width, codes, degree, first).words;
}

inline int64_t vocab_words(int vocab, int width, int target, bool first) {
  return VocabWorkspace(vocab, width, target, first).words;
}

} // namespace sglang::beam
