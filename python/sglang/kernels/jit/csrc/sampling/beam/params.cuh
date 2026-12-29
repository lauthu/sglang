// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <type_traits>

namespace sglang::beam {

// CUDA execution and launch arguments.
constexpr int THREADS_PER_CTA = 256;
constexpr int WARPS_PER_CTA = THREADS_PER_CTA / 32;
constexpr int MAX_INLINE_REQUESTS = 8;

// Each 32-bit half of a packed key consumes three radix digits (11, 11, 10 bits).
constexpr int RADIX_PASSES_PER_WORD = 3;
constexpr int RADIX_PASSES_PER_KEY = 2 * RADIX_PASSES_PER_WORD;
constexpr int RADIX_DIGIT_BITS = (32 + RADIX_PASSES_PER_WORD - 1) / RADIX_PASSES_PER_WORD;
constexpr int RADIX_BINS = 1 << RADIX_DIGIT_BITS;
constexpr int MAX_WINNERS = RADIX_BINS;  // The parent tie-break pass needs one bin per parent.

// CTA-local int32 scratch starts with one sum per warp. After selection,
// stop routing reuses the warp sums and the first scalar for the finished count.
constexpr int AUX_CUTOFF_DIGIT = WARPS_PER_CTA;
constexpr int AUX_REMAINING_NEED = AUX_CUTOFF_DIGIT + 1;
constexpr int AUX_CUTOFF_COUNT = AUX_REMAINING_NEED + 1;
constexpr int CTA_AUX_INTS = AUX_CUTOFF_COUNT + 1;
constexpr int AUX_FINISHED_COUNT = AUX_CUTOFF_DIGIT;

// Global int32 offsets for one request and one selection round. Persistent
// decode uses only the first request's queue counter for the entire grid.
constexpr int STATE_CANDIDATE_COUNT = 0;
constexpr int STATE_WINNER_COUNT = STATE_CANDIDATE_COUNT + 1;
constexpr int STATE_HISTOGRAMS = STATE_WINNER_COUNT + 1;
constexpr int STATE_NEXT_REQUEST = STATE_HISTOGRAMS + RADIX_PASSES_PER_KEY * RADIX_BINS;
constexpr int STATE_BARRIER_ARRIVALS = STATE_NEXT_REQUEST + 1;
constexpr int RADIX_STATE_INTS = STATE_BARRIER_ARRIVALS + 1;
static_assert(RADIX_STATE_INTS % 2 == 0);
constexpr int RADIX_STATE_WORDS = RADIX_STATE_INTS / 2;

// BeamProjection.segment_args packs these records in 64-bit field order.
// Beam 0 reads physical logit row leader. Beam b > 0 reads tail + b - 1.
// Each request writes width beams starting at offset in the packed outputs.
// prior has one score per input beam (just one for prefill).
struct TrieDecodeRequest {
  const int64_t* prefix;  // [width, depth] codes before appending this step.
  const float* prior;
  const int64_t* kv_rows;  // [width] row IDs in req_to_token for D1.
  int64_t width, leader, tail;
  int64_t kv_start;  // Column of the single D1 slot to remap.
  int64_t offset;
};

struct TriePrefillRequest {
  const float* prior;
  int64_t leader, width, offset;
};

struct VocabRequest {
  int64_t width, leader, tail, stop_count;
  const int64_t* stops;  // Sorted token IDs. A nonempty list requires 2 * width candidates.
  const float* prior;
  const int64_t* kv_rows;  // [width] row IDs in table.
  int32_t* table;          // Already advanced to the first KV column to remap.
  int64_t scratch_offset;  // Start of this VocabWorkspace in 64-bit words.
  int64_t offset;
};
static_assert(sizeof(TrieDecodeRequest) == 8 * sizeof(int64_t));
static_assert(sizeof(TriePrefillRequest) == 4 * sizeof(int64_t));
static_assert(sizeof(VocabRequest) == 10 * sizeof(int64_t));

// Offsets and total size in 64-bit words. All requests' states precede their
// winner buffers and candidate keys. D0 reserves one key per code and two
// FP32 partials per CTA. Decode packs 32-bit raw candidate and winner keys
// back-to-back at extra, rounding only their combined size to whole words.
struct TrieWorkspace {
  int32_t key_stride;  // Candidate slots per output beam for decode, including padding.
  int64_t winners, keys, extra, words;

  constexpr TrieWorkspace(int64_t num_requests, int64_t total_width, int32_t codes, int32_t degree, bool first)
      : key_stride(first || codes < degree + 2 ? codes : degree + 2),
        winners(num_requests * RADIX_STATE_WORDS),
        keys(winners + num_requests * MAX_WINNERS),
        extra(keys + (first ? num_requests : total_width) * key_stride),
        words(extra + (first ? num_requests * THREADS_PER_CTA : (extra - keys + num_requests * MAX_WINNERS + 1) / 2)) {}
};

// Inline records travel by value. Indirect launches read a device table.
// Only indirect Trie decode appends CTA group boundaries after the records.
template <typename Request, bool Table>
struct Requests {
  std::conditional_t<Table, const Request*, Request[MAX_INLINE_REQUESTS]> records;
  int32_t num_requests;
  SGL_DEVICE const Request& request(int i) const {
    return records[i];
  }
  SGL_DEVICE const int64_t* cta_group_offsets() const {
    return reinterpret_cast<const int64_t*>(records + num_requests);
  }
};

// Parallel arrays in output rank order. Parent indices are request-local.
struct Output {
  int64_t* tokens;
  int64_t* parents;
  float* scores;
};

// Common Trie outputs and views into TrieWorkspace. Child codes are local
// to the codebook. Add token_start to obtain the vocabulary token ID.
struct TrieOutput : Output {
  int64_t* out_prefix;  // [total_width, depth + 1] when another step follows.
  int32_t* state;
  uint64_t* winners;
  uint64_t* keys;
  const float* logits;  // Contiguous [rows, vocab_size] at D0, [rows, codebook_size] otherwise.
  const int32_t* children;
  int32_t codebook_size, token_start;
};

// D1/D2 look up sorted children in [ptr[parent], ptr[parent + 1]).
template <bool Table>
struct TrieDecodeParams : Requests<TrieDecodeRequest, Table>, TrieOutput {
  const float2* stats;  // [rows, tiles_per_row] K1 (max, shifted sum) pairs.
  const int32_t* ptr;
  const int32_t* rank;  // Sparse D2 only, one (base rank, bitmap) per 32 prefixes.
  int32_t* req_to_token;
  int32_t* old_kv;  // D1 indexes both [total_width, 1] buffers as flat arrays.
  int32_t* new_kv;
  uint32_t* raw;
  uint32_t* raw_winners;
  int64_t kv_pitch;  // req_to_token row stride in int32 elements.
  int32_t key_stride, tiles_per_row;
};

// D0 children list valid root codes first, followed by masked codes for padding.
template <bool Table>
struct TriePrefillParams : Requests<TriePrefillRequest, Table>, TrieOutput {
  const uint8_t* mask;  // [1, codebook_size] root membership, indexed by code.
  float* partial;       // [num_requests, 2, THREADS_PER_CTA] maxima then shifted sums.
  int32_t vocab_size, max_degree;
};

// Native [rows, vocab_size] logits. Stop routing appends a finished region
// of 2 * total_width slots to each packed output array.
template <bool Table>
struct VocabParams : Requests<VocabRequest, Table>, Output {
  const void* logits;
  uint64_t* scratch;
  int32_t* old_kv;  // Both KV buffers are contiguous [total_width, kv_len].
  int32_t* new_kv;
  int64_t* counts;                // Optional flat buffer of survivor counts followed by finished counts.
  int64_t kv_pitch, logit_pitch;  // Physical row strides in elements of the respective tensors.
  int32_t vocab_size, kv_len, total_width;
};

}  // namespace sglang::beam
