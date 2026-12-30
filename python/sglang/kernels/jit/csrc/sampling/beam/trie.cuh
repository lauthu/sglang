// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/warp.cuh>

#include "radix.cuh"
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::beam {

// D0 ranks raw logits because all children share one root and one full-vocabulary normalizer.
// Each active CTA copies winner_score_keys[0..retained_count) to shared cached_winner_score_keys[Limit]
// and zero-fills the tail. Eight lanes rank one key, so each CTA ranks up to 32 keys.
template <int Limit>
SGL_DEVICE void rank_root(
    const uint64_t* winner_score_keys,
    int32_t retained_count,
    uint64_t* cached_winner_score_keys,
    uint64_t& packed_logit_key,
    int32_t& rank) {
  static_assert(Limit % THREADS_PER_CTA == 0 && THREADS_PER_CTA == 256);
  const int32_t tid = threadIdx.x;
  constexpr int lanes_per_winner = 8;
  const int32_t first_winner = blockIdx.x * (THREADS_PER_CTA / lanes_per_winner);
  if (first_winner >= retained_count) return;
#pragma unroll
  for (int j = 0; j < Limit; j += THREADS_PER_CTA) {
    const int32_t i = tid + j;
    cached_winner_score_keys[i] = i < retained_count ? winner_score_keys[i] : 0;
  }
  __syncthreads();

  const int32_t i = first_winner + tid / lanes_per_winner;
  packed_logit_key = cached_winner_score_keys[i];
  const int32_t lane = device::get_lane_id<lanes_per_winner>();
  int32_t num_ahead = 0;
#pragma unroll 4
  for (int j = 0; j < Limit; j += lanes_per_winner) {
    num_ahead += cached_winner_score_keys[j + lane] > packed_logit_key;
  }
  num_ahead = device::warp::reduce_sum<lanes_per_winner>(num_ahead);
  if (lane == 0 && i < retained_count) rank = num_ahead;
}

// Target five CTAs per SM for D0 and four for decode. The launcher checks actual residency.
__global__ __launch_bounds__(THREADS_PER_CTA, 5) void trie_prefill(const __grid_constant__ TriePrefillParams p) {
  __shared__ TrieSharedStorage<true> s;
  const int32_t request_idx = blockIdx.y;
  const int32_t cta = blockIdx.x;
  const int32_t ctas_per_request = gridDim.x;
  const int32_t tid = threadIdx.x;
  const int32_t thread_offset = cta * THREADS_PER_CTA + tid;
  const int32_t thread_stride = ctas_per_request * THREADS_PER_CTA;
  const auto& req = p.request(request_idx);
  const int32_t beam_width = static_cast<int32_t>(req.beam_width);
  const int32_t top_k = min(beam_width, p.codebook_size);
  const int32_t candidate_count = max(top_k, p.max_degree);
  // Current request's contiguous global slices. Each CTA writes one column
  // of lse_partials[2, THREADS_PER_CTA], first the maximum, then the shifted sum.
  const float* row_logits = p.logits + req.leader_row * p.vocab_size;                   // [vocab_size]
  auto* selection_state = p.selection_state + request_idx * RADIX_STATE_I32_COUNT;      // [RADIX_STATE_I32_COUNT]
  auto* candidate_score_keys = p.candidate_score_keys + request_idx * p.codebook_size;  // [codebook_size]
  auto* winner_score_keys = p.winner_score_keys + request_idx * MAX_WINNERS;            // [MAX_WINNERS]
  auto* lse_partials = p.lse_partials + request_idx * (2 * THREADS_PER_CTA);
  const uint32_t neg_inf_key = sortable(-CUDART_INF_F);

  if (candidate_count > MAX_WINNERS) {
    for (int32_t i = thread_offset; i < RADIX_STATE_I32_COUNT; i += thread_stride)
      selection_state[i] = 0;
    reset_histogram(s.cta_histogram);
  } else if (thread_offset == 0) {
    selection_state[STATE_BARRIER_ARRIVALS] = 0;
  }
  for (int32_t i = thread_offset; i < candidate_count; i += thread_stride) {
    const int32_t child_code = p.children[i];
    const uint32_t logit_key = i < p.max_degree ? sortable(row_logits[p.token_start + child_code]) : neg_inf_key;
    if (candidate_count <= MAX_WINNERS) {
      winner_score_keys[i] = pack_candidate_key(logit_key, child_code);
    } else {
      candidate_score_keys[i] = pack_candidate_key(logit_key, child_code);
      count_digit(s.cta_histogram, first_digit(logit_key));
    }
  }

  // The grid barrier publishes CTA maxima. The first radix barrier (or an explicit
  // group barrier on the direct path) publishes the shifted sums for the full vocabulary.
  float peak = -CUDART_INF_F;
  for (int32_t i = thread_offset; i < p.vocab_size; i += thread_stride)
    peak = max_nan(peak, row_logits[i]);
  peak = block_reduce<false>(peak, s.warp_scratch);
  if (tid == 0) {
    lse_partials[cta] = peak;
    s.padding_code_or_offset = -1;
  }
  int32_t phase = segment_sync(selection_state, 0);
  float row_max = block_reduce<false>(tid < ctas_per_request ? lse_partials[tid] : -CUDART_INF_F, s.warp_scratch);
  if (isinf(row_max)) row_max = 0.f;
  float cta_exp_sum = 0.f;
  for (int32_t i = thread_offset; i < p.vocab_size; i += thread_stride) {
    cta_exp_sum = __fadd_rn(cta_exp_sum, expf(__fsub_rn(row_logits[i], row_max)));
  }
  cta_exp_sum = block_reduce<true>(cta_exp_sum, s.warp_scratch);
  if (tid == 0) lse_partials[THREADS_PER_CTA + cta] = cta_exp_sum;
  int32_t retained_count = candidate_count;
  if (candidate_count > MAX_WINNERS) {
    retained_count = select_topk<false, 1>(
        selection_state,
        winner_score_keys,
        candidate_score_keys,
        nullptr,
        nullptr,
        s.cta_histogram,
        s.scan_scratch,
        candidate_count,
        top_k,
        phase);
  } else {
    segment_sync(selection_state, phase);
  }

  const float row_exp_sum =
      block_reduce<true>(tid < ctas_per_request ? lse_partials[THREADS_PER_CTA + tid] : 0.f, s.warp_scratch);
  if (tid == 0) s.warp_scratch[0] = __fadd_rn(logf(row_exp_sum), row_max);
  __syncthreads();

  int32_t rank = -1;
  uint64_t packed_logit_key = 0;
  if (retained_count <= THREADS_PER_CTA) {
    rank_root<THREADS_PER_CTA>(winner_score_keys, retained_count, s.cached_winner_score_keys, packed_logit_key, rank);
  } else {
    rank_root<MAX_WINNERS>(winner_score_keys, retained_count, s.cached_winner_score_keys, packed_logit_key, rank);
  }
  auto write_output = [&](int32_t output_idx, int32_t child_code, float cumulative_score) {
    p.tokens[output_idx] = p.token_start + child_code;
    p.parents[output_idx] = 0;
    p.scores[output_idx] = cumulative_score;
    if (p.out_prefix) p.out_prefix[output_idx] = child_code;
  };
  const int32_t output_offset = static_cast<int32_t>(req.output_offset);
  if (rank >= 0 && rank < top_k) {
    const uint32_t logit_key = static_cast<uint32_t>(packed_logit_key >> 32);
    int32_t child_code = static_cast<int32_t>(~static_cast<uint32_t>(packed_logit_key));
    const float parent_score = req.parent_scores[0];
    float cumulative_score = -CUDART_INF_F;
    if (parent_score != -CUDART_INF_F && logit_key != neg_inf_key)
      cumulative_score = __fadd_rn(parent_score, __fsub_rn(decode_sortable(logit_key), s.warp_scratch[0]));
    // For logits of -inf, keep the code only if the root score is -inf and the code is valid.
    // Otherwise children[0] supplies the first valid code, or 0 for an empty root.
    if (logit_key == neg_inf_key && (parent_score != -CUDART_INF_F || !p.mask[child_code])) child_code = p.children[0];
    write_output(output_offset + rank, child_code, cumulative_score);
    if (rank == 0) s.padding_code_or_offset = child_code;
  }
  if (top_k < beam_width) {
    // When beam_width exceeds the codebook size, only the CTA owning rank 0
    // fills the extra output slots with that winner's code and a score of -inf.
    __syncthreads();
    if (s.padding_code_or_offset >= 0) {
      for (int32_t i = top_k + tid; i < beam_width; i += THREADS_PER_CTA)
        write_output(output_offset + i, s.padding_code_or_offset, -CUDART_INF_F);
    }
  }
}

// Map request-local prefix_codes[beam_width, depth] to a row in child_offsets (C = codebook_size).
// D1 dense   | A    | A
// D2 dense   | A, B | prefix_id = A * C + B
// D2 sparse  | A, B | base_rank + popcount(lower bits) + 1 if present, else sentinel row 0
// Each prefix_rank_bitmap[ceil(C*C/32), 2] row holds a base_rank and a bitmap for 32 consecutive prefix IDs.
// base_rank counts stored prefixes in earlier groups. Only set bits below the prefix bit contribute to popcount.
template <bool Final, bool Sparse>
SGL_DEVICE int32_t trie_parent_row(
    const int64_t* prefix_codes, int32_t parent_id, int32_t codebook_size, const int32_t* prefix_rank_bitmap) {
  if constexpr (!Final) return static_cast<int32_t>(prefix_codes[parent_id]);
  const int32_t prefix_id = static_cast<int32_t>(prefix_codes[2 * parent_id]) * codebook_size +
                            static_cast<int32_t>(prefix_codes[2 * parent_id + 1]);
  if constexpr (!Sparse) return prefix_id;
  const int32_t rank_offset_i32 = 2 * (prefix_id >> 5);
  const uint32_t bitmap = static_cast<uint32_t>(prefix_rank_bitmap[rank_offset_i32 + 1]);
  const uint32_t prefix_bit = 1u << (prefix_id & 31);
  return (bitmap & prefix_bit) ? prefix_rank_bitmap[rank_offset_i32] + __popc(bitmap & (prefix_bit - 1)) + 1 : 0;
}

// Search the sorted slice children[child_offset .. child_offset + child_count) of
// global children[num_edges]. For an empty list no pointer is dereferenced.
// Find gap_idx among missing codes. A child's code minus its position counts preceding gaps.
SGL_DEVICE int32_t padding_code(const int32_t* children, int32_t child_offset, int32_t child_count, int32_t gap_idx) {
  int32_t lo = 0;
  int32_t hi = child_count;
  while (lo < hi) {
    const int32_t mid = (lo + hi) / 2;
    if (children[child_offset + mid] - mid <= gap_idx) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo + gap_idx;
}

// MultiRow reduces up to eight parents in shared warp_partials[parent_in_batch][source_warp].
//          warp 0   warp 1   ...   warp 7
// Row 0    [0][0]   [0][1]         [0][7]   -> warp 0
// Row 1    [1][0]   [1][1]         [1][7]   -> warp 1
// ...
// Row 7    [7][0]   [7][1]         [7][7]   -> warp 7
// Row j maps to parent first_parent + j * parent_stride. Each warp writes one column.
// After the CTA barrier, warp j merges row j if present and broadcasts lane 0's result
// to preserve the operand order of the single-row reduction.
SGL_DEVICE float2
reduce_trie_rows(const TrieDecodeParams& p, const TrieDecodeRequest& req, int32_t first_parent, int32_t parent_stride) {
  // The caller's end-of-batch barrier protects this array before reuse.
  __shared__ float2 warp_partials[WARPS_PER_CTA][WARPS_PER_CTA];
  const int32_t lane = device::get_lane_id();
  const int32_t warp = threadIdx.x / 32;
#pragma unroll 1
  for (int32_t j = 0, parent_id = first_parent; j < WARPS_PER_CTA && parent_id < req.beam_width;
       ++j, parent_id += parent_stride) {
    const int32_t logit_row =
        static_cast<int32_t>(parent_id == 0 ? req.leader_row : req.tail_start_row + parent_id - 1);
    // The physical row is a contiguous [tiles_per_row] slice of K1 pairs.
    const float2 warp_partial = row_warp_partial(p.tile_stats + logit_row * p.tiles_per_row, p.tiles_per_row);
    if (lane == 0) warp_partials[j][warp] = warp_partial;
  }
  __syncthreads();

  float2 normalizer{-CUDART_INF_F, 0.f};
  if (first_parent + warp * parent_stride < req.beam_width) {
    if (lane < WARPS_PER_CTA) normalizer = warp_partials[warp][lane];
    normalizer = butterfly<WARPS_PER_CTA>(normalizer);
    normalizer.x = __shfl_sync(0xffffffff, normalizer.x, 0);
    normalizer.y = __shfl_sync(0xffffffff, normalizer.y, 0);
    normalizer.y = normalizer.x == -CUDART_INF_F ? 0.f : log_fast(normalizer.y);
  }
  return normalizer;
}

// D1 KV remap for one request (O = output_offset, column = kv_start).
// Snapshot | req_to_token[kv_rows[parent_id], column] -> old_kv[O + parent_id]
// Remap    | old_kv[O + parent_id] -> new_kv[O + rank] and req_to_token[kv_rows[rank], column]
// Winners can share a parent or overwrite another winner's source. The radix barriers separate
// all snapshots from the first write to req_to_token. D2 emits final results without remapping KV.
template <bool Final, bool Sparse, bool MultiRow>
SGL_DEVICE void decode_request(const TrieDecodeParams& p, int32_t request_idx, CTAGroup ctas) {
  // Single-row decode reserves a winner cache for the device table path.
  __shared__ TrieSharedStorage<!MultiRow> s;
  const auto& req = p.request(request_idx);
  const int32_t tid = threadIdx.x;
  const int32_t beam_width = static_cast<int32_t>(req.beam_width);
  const int32_t output_offset = static_cast<int32_t>(req.output_offset);
  const int32_t codebook_size = p.codebook_size;
  const int32_t padding_width = min(beam_width, codebook_size);
  const int64_t candidate_offset = static_cast<int64_t>(output_offset) * p.candidate_slots_per_beam;
  auto* selection_state = p.selection_state + request_idx * RADIX_STATE_I32_COUNT;  // [RADIX_STATE_I32_COUNT]
  // Each request reserves beam_width * candidate_slots_per_beam slots in both arrays.
  // candidate_score_keys | variable-length parent spans in reservation order | unused capacity |
  // candidate_logit_keys | matching logit keys in the same slots            | unused capacity |
  // The packed flat_id preserves logical order regardless of which CTA reserves a span first.
  auto* candidate_score_keys = p.candidate_score_keys + candidate_offset;  // [beam_width * candidate_slots_per_beam]
  auto* candidate_logit_keys = p.candidate_logit_keys + candidate_offset;  // Matching sortable logit keys
  const uint32_t neg_inf_key = sortable(-CUDART_INF_F);
  const int32_t thread_offset = ctas.rank * THREADS_PER_CTA + tid;
  const int32_t thread_stride = ctas.size * THREADS_PER_CTA;
  if (MultiRow || !p.request_table) {
    for (int32_t i = thread_offset; i < RADIX_STATE_I32_COUNT; i += thread_stride)
      selection_state[i] = MultiRow && i == STATE_CANDIDATE_COUNT ? beam_width : 0;
  }
  reset_histogram(s.cta_histogram);
  if (MultiRow || !p.request_table) segment_sync(selection_state, 0);

  // MultiRow reserves [0, beam_width) for parent 0 before any atomic reservations.
  // With max_degree <= beam_width <= codebook_size, only parent 0 may need padding.
  // All CTAs in the group share that work.
  if constexpr (MultiRow) {
    for (int32_t i = thread_offset; i < beam_width; i += thread_stride) {
      const int32_t trie_row = trie_parent_row<Final, Sparse>(req.prefix_codes, 0, codebook_size, p.prefix_rank_bitmap);
      const int32_t child_offset = p.child_offsets[trie_row];
      const int32_t child_count = p.child_offsets[trie_row + 1] - child_offset;
      if (i >= child_count) {
        candidate_score_keys[i] =
            pack_candidate_key(neg_inf_key, padding_code(p.children, child_offset, child_count, i - child_count));
        candidate_logit_keys[i] = neg_inf_key;
        count_digit(s.cta_histogram, first_digit(neg_inf_key));
      }
    }
  }

  constexpr int parents_per_cta = MultiRow ? WARPS_PER_CTA : 1;
  constexpr int threads_per_parent = THREADS_PER_CTA / parents_per_cta;
  const int32_t parent_in_batch = MultiRow ? tid / threads_per_parent : 0;
  const int32_t thread_in_parent = MultiRow ? tid % threads_per_parent : tid;
  for (int32_t first_parent = ctas.rank; first_parent < beam_width; first_parent += ctas.size * parents_per_cta) {
    const int32_t parent_id = first_parent + parent_in_batch * ctas.size;
    int32_t logit_row = 0, child_offset = 0, child_count = 0, slots_to_write = 0, write_offset = 0;
    float parent_score = 0.f;
    if (!MultiRow || parent_id < beam_width) {
      logit_row = static_cast<int32_t>(parent_id == 0 ? req.leader_row : req.tail_start_row + parent_id - 1);
      const int32_t trie_row =
          trie_parent_row<Final, Sparse>(req.prefix_codes, parent_id, codebook_size, p.prefix_rank_bitmap);
      child_offset = p.child_offsets[trie_row];
      child_count = p.child_offsets[trie_row + 1] - child_offset;
      // Once earlier parents cover beam_width slots, their IDs outrank any later -inf padding.
      slots_to_write =
          !MultiRow && parent_id * padding_width < beam_width ? max(child_count, padding_width) : child_count;
      parent_score = req.parent_scores[parent_id];
      if (thread_in_parent == 0) {
        if constexpr (MultiRow) {
          if (parent_id != 0) write_offset = atomicAdd(selection_state + STATE_CANDIDATE_COUNT, slots_to_write);
        } else {
          s.padding_code_or_offset = atomicAdd(selection_state + STATE_CANDIDATE_COUNT, slots_to_write);
        }
        if constexpr (!Final)
          p.old_kv[output_offset + parent_id] = p.req_to_token[req.kv_rows[parent_id] * p.kv_pitch + req.kv_start];
      }
    }
    // Incomplete row batches must still participate in every first-level reduction.
    float2 normalizer;
    if constexpr (MultiRow) {
      normalizer = reduce_trie_rows(p, req, first_parent, ctas.size);
      write_offset = __shfl_sync(0xffffffff, write_offset, 0);
    } else {
      // The physical logit row has tiles_per_row K1 pairs.
      normalizer = reduce_row(p.tile_stats + logit_row * p.tiles_per_row, p.tiles_per_row, s.warp_scratch);
      write_offset = s.padding_code_or_offset;
    }
    for (int32_t i = thread_in_parent; i < slots_to_write; i += threads_per_parent) {
      uint32_t score_key = neg_inf_key, logit_key = neg_inf_key;
      int32_t child_code;
      if (i < child_count) {
        child_code = p.children[child_offset + i];
        const float logit = p.logits[logit_row * codebook_size + child_code];
        logit_key = sortable(logit);
        if (parent_score != -CUDART_INF_F && logit != -CUDART_INF_F) {
          score_key = compute_score_key(logit, normalizer, parent_score);
        }
      } else {
        child_code = padding_code(p.children, child_offset, child_count, i - child_count);
      }
      // The logical flat_id uses the full codebook width even for compacted child lists.
      candidate_score_keys[write_offset + i] = pack_candidate_key(score_key, parent_id * codebook_size + child_code);
      candidate_logit_keys[write_offset + i] = logit_key;
      count_digit(s.cta_histogram, first_digit(score_key));
    }
    __syncthreads();
  }

  auto* winner_score_keys = p.winner_score_keys + request_idx * MAX_WINNERS;  // [MAX_WINNERS]
  auto* winner_logit_keys = p.winner_logit_keys + request_idx * MAX_WINNERS;  // [MAX_WINNERS]
  int32_t phase = 1;
  const int32_t retained_count = select_topk<true>(
      selection_state,
      winner_score_keys,
      candidate_score_keys,
      candidate_logit_keys,
      winner_logit_keys,
      s.cta_histogram,
      s.scan_scratch,
      -1,
      beam_width,
      phase,
      codebook_size,
      ctas);
  if (!MultiRow && p.request_table) {
    for (int32_t i = tid; i < retained_count; i += THREADS_PER_CTA)
      s.cached_winner_score_keys[i] = winner_score_keys[i];
    __syncthreads();
    winner_score_keys = s.cached_winner_score_keys;  // Rank the unsorted keys from this CTA's shared copy.
  }
  for (int32_t i = thread_offset / 32; i < retained_count; i += thread_stride / 32) {
    const uint64_t winner_score_key = winner_score_keys[i];
    const int32_t rank = winner_rank<true>(winner_score_keys, retained_count, i, winner_logit_keys, codebook_size);
    if (device::get_lane_id() == 0 && rank < beam_width) {
      const int32_t flat_id = static_cast<int32_t>(~static_cast<uint32_t>(winner_score_key));
      const int32_t parent_id = flat_id / codebook_size;
      int32_t child_code = flat_id % codebook_size;
      // A logit of -inf (including padding) falls back to the first valid child, or 0 for an empty row.
      // A parent score of -inf alone does not change the child code.
      if (winner_logit_keys[i] == neg_inf_key) {
        const int32_t trie_row =
            trie_parent_row<Final, Sparse>(req.prefix_codes, parent_id, codebook_size, p.prefix_rank_bitmap);
        const int32_t child_offset = p.child_offsets[trie_row];
        child_code = child_offset < p.child_offsets[trie_row + 1] ? p.children[child_offset] : 0;
      }
      const int32_t output_idx = output_offset + rank;
      p.tokens[output_idx] = p.token_start + child_code;
      p.parents[output_idx] = parent_id;
      p.scores[output_idx] = decode_sortable(static_cast<uint32_t>(winner_score_key >> 32));
      if constexpr (!Final) {
        p.out_prefix[2 * output_idx] = req.prefix_codes[parent_id];
        p.out_prefix[2 * output_idx + 1] = child_code;
        const int32_t kv_slot = p.old_kv[output_offset + parent_id];
        p.new_kv[output_idx] = kv_slot;
        p.req_to_token[req.kv_rows[rank] * p.kv_pitch + req.kv_start] = kv_slot;
      }
    }
  }
}

// Device-table decode partitions gridDim.x CTAs by consecutive group boundaries.
// Example for widths [512, 1024, 2048] and offsets [0, 2, 5, 10]
// CTA IDs    | 0 1 | 2 3 4 | 5 6 7 8 9 |
// Request    |  0  |   1   |     2     |
// When requests outnumber CTAs, each CTA starts with one request and claims more from the queue.
template <bool Final, bool Sparse, bool MultiRow>
__global__ __launch_bounds__(THREADS_PER_CTA, 4) void trie_decode(const __grid_constant__ TrieDecodeParams p) {
  static_assert(!Sparse || Final);
  const bool use_request_table = !MultiRow && p.request_table != nullptr;
  const int32_t cta_capacity = gridDim.x;
  int32_t request_idx = blockIdx.y;
  CTAGroup ctas{};
  if (use_request_table) {
    // Locate this CTA between consecutive group boundaries.
    const int32_t cta = blockIdx.x;
    const auto* cta_group_offsets = p.cta_group_offsets();  // [min(num_requests, cta_capacity) + 1] CTA offsets
    int32_t lo = 0, hi = min(p.num_requests, cta_capacity);
    while (lo + 1 < hi) {
      const int32_t mid = (lo + hi) / 2;
      if (cta_group_offsets[mid] <= cta) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int32_t first_cta = static_cast<int32_t>(cta_group_offsets[lo]);
    ctas = CTAGroup{cta - first_cta, static_cast<int32_t>(cta_group_offsets[hi]) - first_cta};
    request_idx = lo;

    // One grid-wide initialization per replay, even when a CTA processes several requests.
    for (int64_t i = cta * THREADS_PER_CTA + threadIdx.x;
         i < static_cast<int64_t>(p.num_requests) * RADIX_STATE_I32_COUNT;
         i += cta_capacity * THREADS_PER_CTA) {
      p.selection_state[i] = 0;
    }
    segment_sync(p.selection_state, 0);
  }

  // The two CTA barriers publish the next request index and protect it until all threads have read it.
  __shared__ int32_t next_request_idx;
  while (request_idx < p.num_requests) {
    decode_request<Final, Sparse, MultiRow>(p, request_idx, ctas);
    if (!use_request_table || p.num_requests <= cta_capacity) break;
    if (threadIdx.x == 0) next_request_idx = cta_capacity + atomicAdd(p.selection_state + STATE_NEXT_REQUEST, 1);
    __syncthreads();
    request_idx = next_request_idx;
    __syncthreads();
  }
}

}  // namespace sglang::beam
