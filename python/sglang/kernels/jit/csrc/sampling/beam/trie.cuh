// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/warp.cuh>

#include "radix.cuh"
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::beam {

// Descriptor-backed decode and D0 reuse the histogram once the cutoff is final.
template <bool CacheWinners>
struct TrieScratch {
  union {
    int32_t hist[BINS];
    uint64_t order[CacheWinners ? BINS : 1];
  };
  float warp[2 * WARPS_PER_CTA];
  int32_t aux[AUX_SIZE];
  int32_t base;
};

// D0 ranks raw logits before subtracting the full-vocabulary normalizer.
// Eight lanes share a key, so one CTA can emit 32 winners.
template <int Limit>
SGL_DEVICE void rank_root(const uint64_t* winners, int32_t kept, uint64_t* order, uint64_t& mine, int32_t& rank) {
  static_assert(Limit % BLOCK == 0 && BLOCK == 256);
  const int32_t t = threadIdx.x;
  constexpr int lanes = 8;
  const int32_t begin = blockIdx.x * (BLOCK / lanes);
  if (begin >= kept) return;
#pragma unroll
  for (int j = 0; j < Limit; j += BLOCK) {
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
template <bool Indirect>
__global__ __launch_bounds__(BLOCK, 5) void trie_prefill(const __grid_constant__ TriePrefillParams<Indirect> p) {
  __shared__ TrieScratch<true> s;
  const int32_t group = blockIdx.y;
  const int32_t bx = blockIdx.x;
  const int32_t blocks = gridDim.x;
  const int32_t t = threadIdx.x;
  const int32_t first = bx * BLOCK + t;
  const int32_t stride = blocks * BLOCK;
  const auto& g = p.group(group);
  const int32_t width = static_cast<int32_t>(g.width);
  const int32_t target = min(width, p.codebook_size);
  const int32_t n = max(target, p.max_degree);
  const float* row = p.logits + g.leader * p.vocab_size;
  auto* state = p.state + group * STATE_SIZE;
  auto* keys = p.keys + group * p.codebook_size;
  auto* winners = p.winners + group * BINS;
  auto* partial = p.partial + group * (2 * BLOCK);
  const uint32_t neg = sortable(-CUDART_INF_F);

  if (n > BINS) {
    for (int32_t i = first; i < STATE_SIZE; i += stride)
      state[i] = 0;
    reset_hist(s.hist);
  } else if (first == 0) {
    state[STATE_SIZE - 1] = 0;
  }
  for (int32_t i = first; i < n; i += stride) {
    const int32_t code = p.children[i];
    const uint32_t key = i < p.max_degree ? sortable(row[p.token_start + code]) : neg;
    if (n <= BINS) {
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
  if (t == 0) partial[BLOCK + bx] = subtotal;
  int32_t kept = n;
  if (n > BINS) {
    kept = select_topk<false, 1>(state, winners, keys, nullptr, nullptr, s.hist, s.aux, n, target, phase);
  } else {
    segment_sync(state, phase);
  }

  const float total = block_reduce<true>(t < blocks ? partial[BLOCK + t] : 0.f, s.warp);
  if (t == 0) s.warp[0] = __fadd_rn(logf(total), shift);
  __syncthreads();

  int32_t rank = -1;
  uint64_t mine = 0;
  if (kept <= BLOCK) {
    rank_root<BLOCK>(winners, kept, s.order, mine, rank);
  } else {
    rank_root<BINS>(winners, kept, s.order, mine, rank);
  }
  auto write = [&](int32_t dst, int32_t code, float score) {
    p.tokens[dst] = p.token_start + code;
    p.parents[dst] = 0;
    p.scores[dst] = score;
    if (p.out_prefix) p.out_prefix[dst] = code;
  };
  const int32_t offset = static_cast<int32_t>(g.offset);
  if (rank >= 0 && rank < target) {
    const uint32_t key = static_cast<uint32_t>(mine >> 32);
    int32_t code = static_cast<int32_t>(~static_cast<uint32_t>(mine));
    const float prior = g.prior[0];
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
      for (int32_t i = target + t; i < width; i += BLOCK)
        write(offset + i, s.base, -CUDART_INF_F);
    }
  }
}

template <bool Final, bool Sparse>
SGL_DEVICE int32_t trie_parent(const int64_t* prefix, int32_t row, int32_t c, const int32_t* rank) {
  if constexpr (!Final) return static_cast<int32_t>(prefix[row]);
  const int32_t ab = static_cast<int32_t>(prefix[2 * row]) * c + static_cast<int32_t>(prefix[2 * row + 1]);
  if constexpr (!Sparse) return ab;
  // Each word stores a prefix rank and a bitmap. Absent AB uses the empty sentinel at row zero.
  const int32_t word = 2 * (ab >> 5);
  const uint32_t bits = static_cast<uint32_t>(rank[word + 1]);
  const uint32_t bit = 1u << (ab & 31);
  return (bits & bit) ? rank[word] + __popc(bits & (bit - 1)) + 1 : 0;
}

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
reduce_trie_rows(const TrieDecodeParams<false>& p, const TrieDecodeGroup& g, int32_t base, int32_t step) {
  __shared__ float2 partial[WARPS_PER_CTA][WARPS_PER_CTA];
  const int32_t lane = device::get_lane_id();
  const int32_t warp = threadIdx.x / 32;
#pragma unroll 1
  for (int32_t j = 0, row = base; j < WARPS_PER_CTA && row < g.width; ++j, row += step) {
    const int32_t src = static_cast<int32_t>(row == 0 ? g.leader : g.tail + row - 1);
    const float2 v = row_warp_partial(p.stats + src * p.tiles_per_row, p.tiles_per_row);
    if (lane == 0) partial[j][warp] = v;
  }
  __syncthreads();

  float2 v{-CUDART_INF_F, 0.f};
  if (base + warp * step < g.width) {
    if (lane < WARPS_PER_CTA) v = partial[warp][lane];
    v = butterfly<WARPS_PER_CTA>(v);
    v.x = __shfl_sync(0xffffffff, v.x, 0);
    v.y = __shfl_sync(0xffffffff, v.y, 0);
    v.y = v.x == -CUDART_INF_F ? 0.f : log_fast(v.y);
  }
  return v;
}

template <bool Final, bool Sparse, bool Indirect, bool MultiRow = false>
SGL_DEVICE void decode_team(const TrieDecodeParams<Indirect>& p, int32_t group, Team team) {
  __shared__ TrieScratch<Indirect> s;
  const auto& g = p.group(group);
  const int32_t t = threadIdx.x;
  const int32_t width = static_cast<int32_t>(g.width);
  const int32_t offset = static_cast<int32_t>(g.offset);
  const int32_t c = p.codebook_size;
  const int32_t lower = min(width, c);
  const int64_t first_key = static_cast<int64_t>(offset) * p.key_stride;
  auto* state = p.state + group * STATE_SIZE;
  auto* winners = p.winners + group * BINS;
  auto* raw_winners = p.raw_winners + group * BINS;
  auto* keys = p.keys + first_key;
  auto* raw = p.raw + first_key;
  const uint32_t neg = sortable(-CUDART_INF_F);
  const int32_t first = team.bx * BLOCK + t;
  const int32_t stride = team.blocks * BLOCK;
  if constexpr (!Indirect) {
    for (int32_t i = first; i < STATE_SIZE; i += stride)
      state[i] = MultiRow && i == 0 ? width : 0;
  }
  reset_hist(s.hist);
  if constexpr (!Indirect) segment_sync(state, 0);

  // Grouped decode has max_degree <= width <= C. Reserve [0, width)
  // for parent zero during initialization and share its padding across
  // the team so a single warp never has to fill the entire beam.
  if constexpr (MultiRow) {
    static_assert(!Indirect);
    for (int32_t i = first; i < width; i += stride) {
      const int32_t parent = trie_parent<Final, Sparse>(g.prefix, 0, c, p.rank);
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
  constexpr int threads = BLOCK / rows;
  const int32_t slot = MultiRow ? t / threads : 0;
  const int32_t index = MultiRow ? t % threads : t;
  for (int32_t base = team.bx; base < width; base += team.blocks * rows) {
    const int32_t row = base + slot * team.blocks;
    int32_t src = 0, start = 0, degree = 0, count = 0, pos = 0;
    float prior = 0.f;
    if (!MultiRow || row < width) {
      src = static_cast<int32_t>(row == 0 ? g.leader : g.tail + row - 1);
      const int32_t parent = trie_parent<Final, Sparse>(g.prefix, row, c, p.rank);
      start = p.ptr[parent];
      degree = p.ptr[parent + 1] - start;
      // Later padding loses on (score, -flat) to the first ceil(width / lower) rows.
      count = !MultiRow && row * lower < width ? max(degree, lower) : degree;
      prior = g.prior[row];
      if (index == 0) {
        if constexpr (MultiRow) {
          if (row != 0) pos = atomicAdd(state, count);
        } else {
          s.base = atomicAdd(state, count);
        }
        // Snapshot D1 KV before any winner can overwrite it.
        if constexpr (!Final) p.old_kv[offset + row] = p.req_to_token[g.kv_rows[row] * p.kv_pitch + g.kv_start];
      }
    }
    // Incomplete groups must still participate in every first-level reduction.
    float2 norm;
    if constexpr (MultiRow) {
      norm = reduce_trie_rows(p, g, base, team.blocks);
      pos = __shfl_sync(0xffffffff, pos, 0);
    } else {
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

  int32_t phase = 1;
  const int32_t kept =
      select_topk<true>(state, winners, keys, raw, raw_winners, s.hist, s.aux, -1, width, phase, c, team);
  if constexpr (Indirect) {
    for (int32_t i = t; i < kept; i += BLOCK)
      s.order[i] = winners[i];
    __syncthreads();
    winners = s.order;
  }
  for (int32_t i = first / 32; i < kept; i += stride / 32) {
    const uint64_t winner = winners[i];
    const int32_t rank = winner_rank<true>(winners, kept, i, raw_winners, c);
    if (device::get_lane_id() == 0 && rank < width) {
      const int32_t flat = static_cast<int32_t>(~static_cast<uint32_t>(winner));
      const int32_t row = flat / c;
      int32_t code = flat % c;
      if (raw_winners[i] == neg) {
        const int32_t parent = trie_parent<Final, Sparse>(g.prefix, row, c, p.rank);
        const int32_t start = p.ptr[parent];
        code = start < p.ptr[parent + 1] ? p.children[start] : 0;
      }
      const int32_t dest = offset + rank;
      p.tokens[dest] = p.token_start + code;
      p.parents[dest] = row;
      p.scores[dest] = decode(static_cast<uint32_t>(winner >> 32));
      if constexpr (!Final) {
        p.out_prefix[2 * dest] = g.prefix[row];
        p.out_prefix[2 * dest + 1] = code;
        const int32_t slot = p.old_kv[offset + row];
        p.new_kv[dest] = slot;
        p.req_to_token[g.kv_rows[rank] * p.kv_pitch + g.kv_start] = slot;
      }
    }
  }
}

template <bool Final, bool Sparse, bool Indirect, bool MultiRow = false>
__global__ __launch_bounds__(BLOCK, 4) void trie_decode(const __grid_constant__ TrieDecodeParams<Indirect> p) {
  static_assert(!Sparse || Final);
  if constexpr (!Indirect) {
    decode_team<Final, Sparse, false, MultiRow>(p, blockIdx.y, Team{});
  } else {
    // Descriptor-backed teams have variable CTA counts. The last boundary is the grid size.
    const int32_t capacity = gridDim.x;
    const int32_t block = blockIdx.x;
    const auto* starts = p.starts();
    int32_t lo = 0, hi = min(p.groups, capacity);
    while (lo + 1 < hi) {
      const int32_t mid = (lo + hi) / 2;
      if (starts[mid] <= block) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int32_t begin = static_cast<int32_t>(starts[lo]);
    const Team team{block - begin, static_cast<int32_t>(starts[hi]) - begin};

    // One grid-wide initialization per replay, even when a CTA processes several requests.
    for (int64_t i = block * BLOCK + threadIdx.x; i < static_cast<int64_t>(p.groups) * STATE_SIZE;
         i += capacity * BLOCK) {
      p.state[i] = 0;
    }
    segment_sync(p.state, 0);
    __shared__ int32_t next;
    int32_t group = lo;
    while (group < p.groups) {
      decode_team<Final, Sparse>(p, group, team);
      if (p.groups <= capacity) break;
      // Above capacity each team is a single CTA. Claim another request as soon as it is idle.
      if (threadIdx.x == 0) next = capacity + atomicAdd(p.state + NEXT_REQUEST, 1);
      __syncthreads();
      group = next;
      __syncthreads();
    }
  }
}

}  // namespace sglang::beam
