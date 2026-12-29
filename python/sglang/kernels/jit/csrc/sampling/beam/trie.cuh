// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/warp.cuh>

#include "radix.cuh"
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::beam {

// D0 ranks raw logits before subtracting the full-vocabulary normalizer.
// Eight lanes share a key, so one CTA can emit 32 winners. Copy global
// winners[kept] into the CTA's order[Limit] and zero-fill the unused tail.
// order aliases the now-dead histogram. All threads stage it before ranking.
template <int Limit>
SGL_DEVICE void rank_root(const uint64_t* winners, int32_t kept, uint64_t* order, uint64_t& mine, int32_t& rank) {
  static_assert(Limit % THREADS_PER_CTA == 0 && THREADS_PER_CTA == 256);
  const int32_t t = threadIdx.x;
  constexpr int lanes = 8;
  const int32_t begin = blockIdx.x * (THREADS_PER_CTA / lanes);
  if (begin >= kept) return;
#pragma unroll
  for (int j = 0; j < Limit; j += THREADS_PER_CTA) {
    const int32_t i = t + j;
    order[i] = i < kept ? winners[i] : 0;
  }
  __syncthreads();

  const int32_t i = begin + t / lanes;
  mine = order[i];
  const int32_t lane = device::get_lane_id<lanes>();
  int32_t greater = 0;
#pragma unroll 4
  for (int j = 0; j < Limit; j += lanes) {
    greater += order[j + lane] > mine;
  }
  greater = device::warp::reduce_sum<lanes>(greater);
  if (lane == 0 && i < kept) rank = greater;
}

// Target five CTAs per SM for D0 and four for decode. The launcher checks actual residency.
__global__ __launch_bounds__(THREADS_PER_CTA, 5) void trie_prefill(const __grid_constant__ TriePrefillParams p) {
  __shared__ TrieSharedStorage<true> s;
  const int32_t request_idx = blockIdx.y;
  const int32_t bx = blockIdx.x;
  const int32_t blocks = gridDim.x;
  const int32_t t = threadIdx.x;
  const int32_t first = bx * THREADS_PER_CTA + t;
  const int32_t stride = blocks * THREADS_PER_CTA;
  const auto& req = p.request(request_idx);
  const int32_t width = static_cast<int32_t>(req.width);
  const int32_t target = min(width, p.codebook_size);
  const int32_t n = max(target, p.max_degree);
  // Current request's contiguous global slices. Each CTA writes one column
  // of partial[2, THREADS_PER_CTA], first the maximum, then the shifted sum.
  const float* row = p.logits + req.leader * p.vocab_size;  // [vocab_size]
  auto* state = p.state + request_idx * RADIX_STATE_INTS;   // [RADIX_STATE_INTS]
  auto* keys = p.keys + request_idx * p.codebook_size;      // [codebook_size]
  auto* winners = p.winners + request_idx * MAX_WINNERS;    // [MAX_WINNERS]
  auto* partial = p.partial + request_idx * (2 * THREADS_PER_CTA);
  const uint32_t neg = sortable(-CUDART_INF_F);

  if (n > MAX_WINNERS) {
    for (int32_t i = first; i < RADIX_STATE_INTS; i += stride)
      state[i] = 0;
    reset_hist(s.hist);
  } else if (first == 0) {
    state[STATE_BARRIER_ARRIVALS] = 0;
  }
  for (int32_t i = first; i < n; i += stride) {
    const int32_t code = p.children[i];
    const uint32_t key = i < p.max_degree ? sortable(row[p.token_start + code]) : neg;
    if (n <= MAX_WINNERS) {
      winners[i] = pack(key, code);
    } else {
      keys[i] = pack(key, code);
      add_hist(s.hist, first_digit(key));
    }
  }

  // Piggyback the two full-row reductions on the initialization and radix barriers.
  float peak = -CUDART_INF_F;
  for (int32_t i = first; i < p.vocab_size; i += stride)
    peak = max_nan(peak, row[i]);
  peak = block_reduce<false>(peak, s.warp);
  if (t == 0) {
    partial[bx] = peak;
    s.base = -1;
  }
  int32_t phase = segment_sync(state, 0);
  float shift = block_reduce<false>(t < blocks ? partial[t] : -CUDART_INF_F, s.warp);
  if (isinf(shift)) shift = 0.f;
  float subtotal = 0.f;
  for (int32_t i = first; i < p.vocab_size; i += stride) {
    subtotal = __fadd_rn(subtotal, expf(__fsub_rn(row[i], shift)));
  }
  subtotal = block_reduce<true>(subtotal, s.warp);
  if (t == 0) partial[THREADS_PER_CTA + bx] = subtotal;
  int32_t kept = n;
  if (n > MAX_WINNERS) {
    kept = select_topk<false, 1>(state, winners, keys, nullptr, nullptr, s.hist, s.aux, n, target, phase);
  } else {
    segment_sync(state, phase);
  }

  const float total = block_reduce<true>(t < blocks ? partial[THREADS_PER_CTA + t] : 0.f, s.warp);
  if (t == 0) s.warp[0] = __fadd_rn(logf(total), shift);
  __syncthreads();

  int32_t rank = -1;
  uint64_t mine = 0;
  if (kept <= THREADS_PER_CTA) {
    rank_root<THREADS_PER_CTA>(winners, kept, s.order, mine, rank);
  } else {
    rank_root<MAX_WINNERS>(winners, kept, s.order, mine, rank);
  }
  auto write = [&](int32_t dst, int32_t code, float score) {
    p.tokens[dst] = p.token_start + code;
    p.parents[dst] = 0;
    p.scores[dst] = score;
    if (p.out_prefix) p.out_prefix[dst] = code;
  };
  const int32_t offset = static_cast<int32_t>(req.offset);
  if (rank >= 0 && rank < target) {
    const uint32_t key = static_cast<uint32_t>(mine >> 32);
    int32_t code = static_cast<int32_t>(~static_cast<uint32_t>(mine));
    const float prior = req.prior[0];
    float score = -CUDART_INF_F;
    if (prior != -CUDART_INF_F && key != neg) score = __fadd_rn(prior, __fsub_rn(decode(key), s.warp[0]));
    // A dead parent retains a legal child. A padding slot uses the first child.
    if (key == neg && (prior != -CUDART_INF_F || !p.mask[code])) code = p.children[0];
    write(offset + rank, code, score);
    if (rank == 0) s.base = code;
  }
  if (target < width) {
    // Only the block that found rank zero pads the excess beam slots.
    __syncthreads();
    if (s.base >= 0) {
      for (int32_t i = target + t; i < width; i += THREADS_PER_CTA)
        write(offset + i, s.base, -CUDART_INF_F);
    }
  }
}

// prefix[width, Final ? 2 : 1] is request-local. Only sparse D2 reads
// rank[ceil(c*c/32), 2] from the shared global index. Dense calls pass null.
template <bool Final, bool Sparse>
SGL_DEVICE int32_t trie_parent(const int64_t* prefix, int32_t row, int32_t c, const int32_t* rank) {
  if constexpr (!Final) return static_cast<int32_t>(prefix[row]);
  const int32_t ab = static_cast<int32_t>(prefix[2 * row]) * c + static_cast<int32_t>(prefix[2 * row + 1]);
  if constexpr (!Sparse) return ab;
  // Each int32 pair stores a prefix rank and a bitmap. Absent AB uses the empty sentinel at row zero.
  const int32_t word = 2 * (ab >> 5);
  const uint32_t bits = static_cast<uint32_t>(rank[word + 1]);
  const uint32_t bit = 1u << (ab & 31);
  return (bits & bit) ? rank[word] + __popc(bits & (bit - 1)) + 1 : 0;
}

// Search within the sorted slice children[start .. start + degree) of the
// global children[num_edges]. For an empty list no pointer is dereferenced.
// Invert the rank of the j-th gap. Each child's code minus its position counts preceding gaps.
SGL_DEVICE int32_t padding_code(const int32_t* children, int32_t start, int32_t degree, int32_t j) {
  int32_t lo = 0;
  int32_t hi = degree;
  while (lo < hi) {
    const int32_t mid = (lo + hi) / 2;
    if (children[start + mid] - mid <= j) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo + j;
}

// Reduce up to eight parents with one CTA barrier. Each warp finishes
// one row and consumes its own result. Only lane zero has the reference
// butterfly order because merge_pair rounds its two operands differently.
SGL_DEVICE float2
reduce_trie_rows(const TrieDecodeParams& p, const TrieDecodeRequest& req, int32_t base, int32_t step) {
  // MultiRow-only CTA storage, WARPS_PER_CTA squared float2 pairs.
  // [parent within batch, source warp] is published at the barrier below
  // and reused after the caller's end-of-batch barrier.
  __shared__ float2 partial[WARPS_PER_CTA][WARPS_PER_CTA];
  const int32_t lane = device::get_lane_id();
  const int32_t warp = threadIdx.x / 32;
#pragma unroll 1
  for (int32_t j = 0, row = base; j < WARPS_PER_CTA && row < req.width; ++j, row += step) {
    const int32_t src = static_cast<int32_t>(row == 0 ? req.leader : req.tail + row - 1);
    // The physical row is a contiguous [tiles_per_row] slice of K1 pairs.
    const float2 v = row_warp_partial(p.stats + src * p.tiles_per_row, p.tiles_per_row);
    if (lane == 0) partial[j][warp] = v;
  }
  __syncthreads();

  float2 v{-CUDART_INF_F, 0.f};
  if (base + warp * step < req.width) {
    if (lane < WARPS_PER_CTA) v = partial[warp][lane];
    v = butterfly<WARPS_PER_CTA>(v);
    v.x = __shfl_sync(0xffffffff, v.x, 0);
    v.y = __shfl_sync(0xffffffff, v.y, 0);
    v.y = v.x == -CUDART_INF_F ? 0.f : log_fast(v.y);
  }
  return v;
}

// Compact legal children and the padding that can still reach the top W.
// The request's CTAs finish scoring and snapshotting D1 slots before the
// radix barriers release winners to update KV. D2 only emits the final ranking.
template <bool Final, bool Sparse, bool MultiRow>
SGL_DEVICE void decode_request(const TrieDecodeParams& p, int32_t request_idx, CTAGroup ctas) {
  // Single-row decode reserves a winner cache for the device table path.
  __shared__ TrieSharedStorage<!MultiRow> s;
  const auto& req = p.request(request_idx);
  const int32_t t = threadIdx.x;
  const int32_t width = static_cast<int32_t>(req.width);
  const int32_t offset = static_cast<int32_t>(req.offset);
  const int32_t c = p.codebook_size;
  const int32_t lower = min(width, c);
  const int64_t first_key = static_cast<int64_t>(offset) * p.key_stride;
  auto* state = p.state + request_idx * RADIX_STATE_INTS;  // [RADIX_STATE_INTS]
  // Current request's compacted global candidates share the same flat index.
  auto* keys = p.keys + first_key;  // [width * key_stride] packed keys
  auto* raw = p.raw + first_key;    // [width * key_stride] raw logits
  const uint32_t neg = sortable(-CUDART_INF_F);
  const int32_t first = ctas.rank * THREADS_PER_CTA + t;
  const int32_t stride = ctas.size * THREADS_PER_CTA;
  if (MultiRow || !p.request_table) {
    for (int32_t i = first; i < RADIX_STATE_INTS; i += stride)
      state[i] = MultiRow && i == STATE_CANDIDATE_COUNT ? width : 0;
  }
  reset_hist(s.hist);
  if (MultiRow || !p.request_table) segment_sync(state, 0);

  // Multi-row decode has max_degree <= width <= C. Reserve [0, width)
  // for parent zero during initialization and share its padding across
  // the CTA group so a single warp never has to fill the entire beam.
  if constexpr (MultiRow) {
    for (int32_t i = first; i < width; i += stride) {
      const int32_t parent = trie_parent<Final, Sparse>(req.prefix, 0, c, p.rank);
      const int32_t start = p.ptr[parent];
      const int32_t degree = p.ptr[parent + 1] - start;
      if (i >= degree) {
        keys[i] = pack(neg, padding_code(p.children, start, degree, i - degree));
        raw[i] = neg;
        add_hist(s.hist, first_digit(neg));
      }
    }
  }

  constexpr int rows = MultiRow ? WARPS_PER_CTA : 1;
  constexpr int threads = THREADS_PER_CTA / rows;
  const int32_t slot = MultiRow ? t / threads : 0;
  const int32_t index = MultiRow ? t % threads : t;
  for (int32_t base = ctas.rank; base < width; base += ctas.size * rows) {
    const int32_t row = base + slot * ctas.size;
    int32_t src = 0, start = 0, degree = 0, count = 0, pos = 0;
    float prior = 0.f;
    if (!MultiRow || row < width) {
      src = static_cast<int32_t>(row == 0 ? req.leader : req.tail + row - 1);
      const int32_t parent = trie_parent<Final, Sparse>(req.prefix, row, c, p.rank);
      start = p.ptr[parent];
      degree = p.ptr[parent + 1] - start;
      // Later padding loses on (score, -flat) to the first ceil(width / lower) rows.
      count = !MultiRow && row * lower < width ? max(degree, lower) : degree;
      prior = req.prior[row];
      if (index == 0) {
        if constexpr (MultiRow) {
          if (row != 0) pos = atomicAdd(state + STATE_CANDIDATE_COUNT, count);
        } else {
          s.base = atomicAdd(state + STATE_CANDIDATE_COUNT, count);
        }
        // Snapshot D1 KV before any winner can overwrite it.
        if constexpr (!Final) p.old_kv[offset + row] = p.req_to_token[req.kv_rows[row] * p.kv_pitch + req.kv_start];
      }
    }
    // Incomplete row batches must still participate in every first-level reduction.
    float2 norm;
    if constexpr (MultiRow) {
      norm = reduce_trie_rows(p, req, base, ctas.size);
      pos = __shfl_sync(0xffffffff, pos, 0);
    } else {
      // stats for this physical row span [tiles_per_row] float2 pairs.
      norm = reduce_row(p.stats + src * p.tiles_per_row, p.tiles_per_row, s.warp);
      pos = s.base;
    }
    for (int32_t i = index; i < count; i += threads) {
      uint32_t key = neg, value = neg;
      int32_t code;
      if (i < degree) {
        code = p.children[start + i];
        const float z = p.logits[src * c + code];
        value = sortable(z);
        if (prior != -CUDART_INF_F && z != -CUDART_INF_F) {
          key = score_key(z, norm, prior);
        }
      } else {
        code = padding_code(p.children, start, degree, i - degree);
      }
      // The dense and CSR references both rank a C-wide masked row.
      keys[pos + i] = pack(key, row * c + code);
      raw[pos + i] = value;
      add_hist(s.hist, first_digit(key));
    }
    __syncthreads();
  }

  auto* winners = p.winners + request_idx * MAX_WINNERS;          // [MAX_WINNERS]
  auto* raw_winners = p.raw_winners + request_idx * MAX_WINNERS;  // [MAX_WINNERS]
  int32_t phase = 1;
  const int32_t kept =
      select_topk<true>(state, winners, keys, raw, raw_winners, s.hist, s.aux, -1, width, phase, c, ctas);
  if (!MultiRow && p.request_table) {
    for (int32_t i = t; i < kept; i += THREADS_PER_CTA)
      s.order[i] = winners[i];
    __syncthreads();
    winners = s.order;  // [kept] ranked from this CTA's shared copy
  }
  for (int32_t i = first / 32; i < kept; i += stride / 32) {
    const uint64_t winner = winners[i];
    const int32_t rank = winner_rank<true>(winners, kept, i, raw_winners, c);
    if (device::get_lane_id() == 0 && rank < width) {
      const int32_t flat = static_cast<int32_t>(~static_cast<uint32_t>(winner));
      const int32_t row = flat / c;
      int32_t code = flat % c;
      if (raw_winners[i] == neg) {
        const int32_t parent = trie_parent<Final, Sparse>(req.prefix, row, c, p.rank);
        const int32_t start = p.ptr[parent];
        code = start < p.ptr[parent + 1] ? p.children[start] : 0;
      }
      const int32_t dest = offset + rank;
      p.tokens[dest] = p.token_start + code;
      p.parents[dest] = row;
      p.scores[dest] = decode(static_cast<uint32_t>(winner >> 32));
      if constexpr (!Final) {
        p.out_prefix[2 * dest] = req.prefix[row];
        p.out_prefix[2 * dest + 1] = code;
        const int32_t slot = p.old_kv[offset + row];
        p.new_kv[dest] = slot;
        p.req_to_token[req.kv_rows[rank] * p.kv_pitch + req.kv_start] = slot;
      }
    }
  }
}

template <bool Final, bool Sparse, bool MultiRow>
__global__ __launch_bounds__(THREADS_PER_CTA, 4) void trie_decode(const __grid_constant__ TrieDecodeParams p) {
  static_assert(!Sparse || Final);
  // Inline launches use one grid row per request. A device table partitions
  // a flat grid into CTA groups and queues requests beyond resident capacity.
  const bool use_request_table = !MultiRow && p.request_table != nullptr;
  const int32_t capacity = gridDim.x;
  int32_t request_idx = blockIdx.y;
  CTAGroup ctas{};
  if (use_request_table) {
    // Locate this CTA in the half-open intervals [starts[i], starts[i + 1]).
    const int32_t block = blockIdx.x;
    const auto* starts = p.cta_group_offsets();  // [min(num_requests, capacity) + 1] CTA offsets
    int32_t lo = 0, hi = min(p.num_requests, capacity);
    while (lo + 1 < hi) {
      const int32_t mid = (lo + hi) / 2;
      if (starts[mid] <= block) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int32_t begin = static_cast<int32_t>(starts[lo]);
    ctas = CTAGroup{block - begin, static_cast<int32_t>(starts[hi]) - begin};
    request_idx = lo;

    // One grid-wide initialization per replay, even when a CTA processes several requests.
    for (int64_t i = block * THREADS_PER_CTA + threadIdx.x; i < static_cast<int64_t>(p.num_requests) * RADIX_STATE_INTS;
         i += capacity * THREADS_PER_CTA) {
      p.state[i] = 0;
    }
    segment_sync(p.state, 0);
  }

  // Above capacity each group has one CTA. Thread zero broadcasts the next
  // request index between barriers before the shared slot is reused.
  __shared__ int32_t next;
  while (request_idx < p.num_requests) {
    decode_request<Final, Sparse, MultiRow>(p, request_idx, ctas);
    if (!use_request_table || p.num_requests <= capacity) break;
    if (threadIdx.x == 0) next = capacity + atomicAdd(p.state + STATE_NEXT_REQUEST, 1);
    __syncthreads();
    request_idx = next;
    __syncthreads();
  }
}

}  // namespace sglang::beam
