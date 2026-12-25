// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <type_traits>

namespace sglang::beam {

constexpr int BLOCK = 256;
constexpr int WARPS_PER_CTA = BLOCK / 32;
// Each half of a packed key consumes three radix digits (11, 11, 10 bits).
constexpr int WORD_PASSES = 3;
constexpr int KEY_PASSES = 2 * WORD_PASSES;
constexpr int DIGIT_BITS = (32 + WORD_PASSES - 1) / WORD_PASSES;
constexpr int BINS = 1 << DIGIT_BITS;
constexpr int AUX_SIZE = WARPS_PER_CTA + 3;
constexpr int HIST_OFFSET = 2;  // Candidate and winner counts precede the histograms.
constexpr int NEXT_REQUEST = HIST_OFFSET + KEY_PASSES * BINS;
constexpr int STATE_SIZE = NEXT_REQUEST + 2;
constexpr int INLINE_GROUPS = 8;

// The same request record is passed by value or read from a graph-owned
// device table. Its offsets count elements, including on padded rows.
struct TrieDecodeGroup {
  const int64_t* prefix;
  const float* prior;
  const int64_t* kv_rows;
  int64_t width, leader, tail, kv_start, offset;
};
struct TriePrefillGroup {
  const float* prior;
  int64_t leader, width, offset;
};
struct VocabGroup {
  int64_t width, leader, tail, stop_count;
  const int64_t* stops;
  const float* prior;
  const int64_t* kv_rows;
  int32_t* table;
  int64_t scratch_offset;
  int64_t offset;
};
static_assert(sizeof(TrieDecodeGroup) == 8 * sizeof(int64_t));
static_assert(sizeof(TriePrefillGroup) == 4 * sizeof(int64_t));
static_assert(sizeof(VocabGroup) == 10 * sizeof(int64_t));

// All scratch offsets and allocation sizes count 64-bit words. The two
// 32-bit regions for raw candidate and winner keys are adjacent.
static_assert(STATE_SIZE % 2 == 0);
struct TrieWorkspace {
  int32_t key_stride;
  int64_t winners, keys, extra, words;

  constexpr TrieWorkspace(int64_t groups, int64_t width, int32_t codes, int32_t degree, bool first)
      : key_stride(first || codes < degree + 2 ? codes : degree + 2),
        winners(groups * (STATE_SIZE / 2)),
        keys(winners + groups * BINS),
        extra(keys + (first ? groups : width) * key_stride),
        words(extra + (first ? groups * BLOCK : (extra - keys + groups * BINS + 1) / 2)) {}
};

template <typename Group, bool Table>
struct Requests {
  std::conditional_t<Table, const Group*, Group[INLINE_GROUPS]> records;
  int32_t groups;
  SGL_DEVICE const Group& group(int i) const {
    return records[i];
  }
  SGL_DEVICE const int64_t* starts() const {
    return reinterpret_cast<const int64_t*>(records + groups);
  }
};

struct Output {
  int64_t* tokens;
  int64_t* parents;
  float* scores;
};

struct TrieOutput : Output {
  int64_t* out_prefix;
  int32_t* state;
  uint64_t* winners;
  uint64_t* keys;
  const float* logits;
  const int32_t* children;
  int32_t codebook_size, token_start;
};

template <bool Table>
struct TrieDecodeParams : Requests<TrieDecodeGroup, Table>, TrieOutput {
  const float2* stats;
  const int32_t* ptr;
  const int32_t* rank;
  int32_t* req_to_token;
  int32_t* old_kv;
  int32_t* new_kv;
  uint32_t* raw;
  uint32_t* raw_winners;
  int64_t kv_pitch;
  int32_t key_stride, tiles_per_row;
};

template <bool Table>
struct TriePrefillParams : Requests<TriePrefillGroup, Table>, TrieOutput {
  const uint8_t* mask;
  float* partial;
  int32_t vocab_size, max_degree;
};

template <bool Table>
struct VocabParams : Requests<VocabGroup, Table>, Output {
  const void* logits;
  uint64_t* scratch;
  int32_t* old_kv;
  int32_t* new_kv;
  int64_t* counts;
  int64_t kv_pitch, logit_pitch;
  int32_t vocab_size, kv_len, total_width;
};

}  // namespace sglang::beam
