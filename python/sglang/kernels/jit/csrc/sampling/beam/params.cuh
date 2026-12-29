// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "workspace.cuh"
#include <type_traits>

namespace sglang::beam {

constexpr int MAX_INLINE_REQUESTS = 8;

// Python's BeamProjection.segment_args packs one record per request in
// 64-bit field order. Pointers borrow contiguous, row-major device storage
// unless a pitch is given. Only the explicitly optional views may be null.
//
// width is this request's beam count. Beam 0 reads physical logit row
// leader, beam b > 0 reads tail + b - 1. offset counts output beams before
// this request in the launch. total_width is the sum of all request widths.
struct TrieDecodeRequest {
  const int64_t* prefix;   // [width, depth] local codes before appending this step
  const float* prior;      // [width] cumulative log probabilities
  const int64_t* kv_rows;  // [width] row IDs in req_to_token on D1, null on D2
  int64_t width, leader, tail;
  int64_t kv_start;  // Column of the single D1 slot to remap.
  int64_t offset;
};

struct TriePrefillRequest {
  const float* prior;  // [1] root score
  int64_t leader, width, offset;
};

struct VocabRequest {
  int64_t width, leader, tail, stop_count;
  const int64_t* stops;    // [stop_count] sorted token IDs, null when empty
  const float* prior;      // [1] on prefill, [width] on decode
  const int64_t* kv_rows;  // [width] row IDs in table, null when kv_len == 0
  int32_t*
      table;  // [num_req_slots, kv_len] from the first remapped column, stride kv_pitch int32s, null if kv_len == 0
  int64_t scratch_offset;  // First 64-bit word of this request's VocabWorkspaceLayout.
  int64_t offset;
};
static_assert(sizeof(TrieDecodeRequest) == 8 * sizeof(int64_t));
static_assert(sizeof(TriePrefillRequest) == 4 * sizeof(int64_t));
static_assert(sizeof(VocabRequest) == 10 * sizeof(int64_t));

// The kernel arguments hold up to MAX_INLINE_REQUESTS (8) records by value.
// A non-null request_table selects a contiguous device array of num_requests
// records instead. Its storage must outlive the launch and any graph replay.
template <typename Request>
struct Requests {
  Request inline_requests[MAX_INLINE_REQUESTS];
  const Request* request_table;
  int32_t num_requests;
  SGL_DEVICE const Request& request(int i) const {
    return request_table ? request_table[i] : inline_requests[i];
  }
  // Only Trie decode with a device table appends CTA group boundaries.
  // These min(num_requests, gridDim.x) + 1 int64 offsets span [0, gridDim.x].
  SGL_DEVICE const int64_t* cta_group_offsets() const {
    return reinterpret_cast<const int64_t*>(request_table + num_requests);
  }
};

// Parallel arrays in rank order. output_slots = total_width without stop
// routing or 3 * total_width with it. Survivors start at offset. Finished
// candidates occupy 2 * width slots at total_width + 2 * offset.
struct Output {
  int64_t* tokens;   // [output_slots] vocabulary IDs
  int64_t* parents;  // [output_slots] request-local input beam indices
  float* scores;     // [output_slots] cumulative log probabilities
};

// Per-launch bindings copied from the host. The three workspace pointers
// preserve the field order of the launch arguments. K = candidate_slots
// from TrieWorkspaceLayout, C = codebook_size. Add token_start to a local
// child code to obtain a vocabulary token ID.
struct TrieOutput : Output {
  int64_t* out_prefix;      // [total_width, depth + 1] local codes, null on the final step
  int32_t* state;           // [num_requests, RADIX_STATE_INTS]
  uint64_t* winners;        // [num_requests, MAX_WINNERS]
  uint64_t* keys;           // [K] packed candidates
  const float* logits;      // [num_rows, vocab_size] at D0, [num_rows, C] on decode
  const int32_t* children;  // [C] at D0, [num_edges] sorted within each decode row, may be null if empty
  int32_t codebook_size, token_start;
};

// D1/D2 use children[ptr[parent] .. ptr[parent + 1]). Dense tables have
// C^depth parent rows. Sparse D2 has one empty sentinel row followed by
// one row per stored prefix. KV inputs and outputs are null on D2.
struct TrieDecodeParams : Requests<TrieDecodeRequest>, TrieOutput {
  const float2* stats;    // [num_rows, tiles_per_row] K1 (peak, shifted sum) pairs, one per packed int64
  const int32_t* ptr;     // [num_parent_rows + 1] offsets in child elements
  const int32_t* rank;    // [ceil(C*C/32), 2] (base rank, bitmap) per 32 AB prefixes, null for dense
  int32_t* req_to_token;  // [num_req_slots, kv_pitch] D1 token slots
  int32_t* old_kv;        // [total_width, 1] D1 snapshot, indexed flat
  int32_t* new_kv;        // [total_width, 1] D1 remap, indexed flat
  uint32_t* raw;          // [K] sortable raw logits
  uint32_t* raw_winners;  // [num_requests, MAX_WINNERS] immediately after raw
  int64_t kv_pitch;       // req_to_token row stride in int32 elements.
  int32_t key_stride, tiles_per_row;
};

// D0 children list valid root codes first, followed by masked codes for padding.
struct TriePrefillParams : Requests<TriePrefillRequest>, TrieOutput {
  const uint8_t* mask;  // [1, C] root membership, indexed by code
  float* partial;       // [num_requests, 2, THREADS_PER_CTA] maxima then shifted sums
  int32_t vocab_size, max_degree;
};

// Per-launch native vocabulary bindings. KV snapshots, outputs and scratch
// are separate allocations. kv_len == 0 disables both KV buffers.
struct VocabParams : Requests<VocabRequest>, Output {
  const void* logits;             // T[num_rows, vocab_size], physical row stride logit_pitch elements of T
  uint64_t* scratch;              // [sum(request.total_words)] concatenated VocabWorkspaceLayout slices
  int32_t* old_kv;                // [total_width, kv_len] snapshot, null if disabled
  int32_t* new_kv;                // [total_width, kv_len] remap, null if disabled
  int64_t* counts;                // [2 * num_requests] survivor then finished counts, null without stop routing
  int64_t kv_pitch, logit_pitch;  // Physical row strides in elements of the respective tensors.
  int32_t vocab_size, kv_len, total_width;
};

}  // namespace sglang::beam
