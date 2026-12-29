// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/warp.cuh>

#include <cuda/atomic>

#include "lse.cuh"
#include <cooperative_groups.h>

namespace sglang::beam {

// Rank and size within the CTAs cooperating on one request. A rectangular
// grid uses each grid row as a group. Persistent decode supplies its own bounds.
struct CTAGroup {
  int32_t rank = static_cast<int32_t>(blockIdx.x);
  int32_t size = static_cast<int32_t>(gridDim.x);
};

// Phase zero publishes initialization across the resident grid. Requests
// can then take different numbers of passes. For a multi-CTA group, each CTA contributes one
// arrival per local phase, so the cumulative counter needs no reset.
SGL_DEVICE int segment_sync(int* state, int phase, CTAGroup ctas = {}) {
  if (phase == 0) {
    cooperative_groups::this_grid().sync();
  } else {
    __syncthreads();
    if (threadIdx.x == 0 && ctas.size > 1) {
      cuda::atomic_ref<int, cuda::thread_scope_device> arrivals(state[STATE_BARRIER_ARRIVALS]);
      arrivals.fetch_add(1, cuda::memory_order_acq_rel);
      while (arrivals.load(cuda::memory_order_acquire) < ctas.size * phase) {
      }
    }
    __syncthreads();
  }
  return phase + 1;
}

SGL_DEVICE uint32_t sortable(float value) {
  const auto bits = __float_as_uint(value);
  return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

SGL_DEVICE uint32_t score_key(float z, float2 norm, float prior) {
  return sortable(__fadd_rn(prior, __fsub_rn(__fsub_rn(z, norm.x), norm.y)));
}

SGL_DEVICE float decode(uint32_t key) {
  return __uint_as_float(key & 0x80000000u ? key ^ 0x80000000u : ~key);
}
SGL_DEVICE uint64_t raw_key(uint32_t raw, uint64_t key) {
  return (uint64_t{raw} << 32) | static_cast<uint32_t>(key);
}
SGL_DEVICE uint64_t pack(uint32_t key, int slot) {
  return raw_key(key, ~static_cast<uint32_t>(slot));
}

template <bool Raw>
SGL_DEVICE int winner_rank(const uint64_t* winners, int kept, int index, const uint32_t* raw, int row_size) {
  const auto mine = winners[index];
  // Only within the same parent and equal rounded score does the original
  // logit take precedence over the inverted index.
  uint64_t top = 0, bottom = 0, value = 0;
  if constexpr (Raw) {
    top = mine + ((~static_cast<uint32_t>(mine)) % static_cast<uint32_t>(row_size));
    bottom = top - (row_size - 1);
    value = raw_key(raw[index], mine);
  }
  int greater = 0;
  for (int i = device::get_lane_id(); i < kept; i += 32) {
    const auto other = winners[i];
    bool ahead = other > mine;
    if constexpr (Raw) {
      if (other >= bottom && other <= top) ahead = raw_key(raw[i], other) > value;
    }
    greater += ahead;
  }
  return device::warp::reduce_sum<32>(greater);
}

SGL_DEVICE void reset_hist(int* hist) {
#pragma unroll
  for (int j = 0; j < RADIX_BINS; j += THREADS_PER_CTA)
    hist[threadIdx.x + j] = 0;
  __syncthreads();
}
SGL_DEVICE int first_digit(uint32_t key) {
  return key >> (32 - RADIX_DIGIT_BITS);
}
SGL_DEVICE void add_hist(int* hist, int digit) {
  atomicAdd(hist + digit, 1);
}

SGL_DEVICE void publish(int* hist, int* dest) {
  __syncthreads();
#pragma unroll
  for (int j = 0; j < RADIX_BINS; j += THREADS_PER_CTA) {
    const int i = threadIdx.x + j;
    if (hist[i]) atomicAdd(dest + i, hist[i]);
  }
}

// Scan the descending histogram to locate the rank inside the boundary bin.
SGL_DEVICE int choose(const int* src, int& need, int& equal, int* hist, int* aux) {
  constexpr int N = RADIX_BINS / THREADS_PER_CTA;
  const int t = threadIdx.x;
  const int warp = t / 32;
  const int lane = device::get_lane_id();
#pragma unroll
  for (int j = 0; j < RADIX_BINS; j += THREADS_PER_CTA)
    hist[t + j] = src[RADIX_BINS - 1 - t - j];
  __syncthreads();
  int counts[N], total = 0;
#pragma unroll
  for (int j = 0; j < N; j++) {
    counts[j] = hist[N * t + j];
    total += counts[j];
  }
  const int inclusive = device::warp::inclusive_sum(total, lane);
  if (lane == 31) aux[warp] = inclusive;
  __syncthreads();
  int before = inclusive - total;
#pragma unroll
  for (int j = 0; j < WARPS_PER_CTA; j++)
    if (warp > j) before += aux[j];
  if (before < need && need <= before + total) {
    int remaining = need - before;
#pragma unroll
    for (int j = 0; j < N; j++) {
      if (remaining > 0 && remaining <= counts[j]) {
        aux[AUX_CUTOFF_DIGIT] = RADIX_BINS - 1 - (N * t + j);
        aux[AUX_REMAINING_NEED] = remaining;
        aux[AUX_CUTOFF_COUNT] = counts[j];
      }
      remaining -= counts[j];
    }
  }
  __syncthreads();
  need = aux[AUX_REMAINING_NEED];
  equal = aux[AUX_CUTOFF_COUNT];
  return aux[AUX_CUTOFF_DIGIT];
}

// A request shares global state and packed keys (score, inverted flat ID).
// Each CTA builds a private histogram and scans the combined counts in the
// same order. Only the cutoff bin needs another digit when too many keys tie.
struct Radix {
  int* state;
  int* hist;
  int* aux;
  const uint64_t* keys;
  const uint32_t* raw;
  int n, width;  // Candidate count and requested top-k.
  CTAGroup ctas;

  // The score producer contributes the first digit. Stop once all ties fit the rank buffer.
  template <int MinPass, int Passes, bool Raw = false>
  SGL_DEVICE uint64_t refine(int& phase, int& need, int& kept, uint64_t lower = 0, uint64_t upper = 0) const {
    const int first = ctas.rank * THREADS_PER_CTA + threadIdx.x;
    const int stride = ctas.size * THREADS_PER_CTA;
    uint64_t prefix = 0;
#pragma unroll 1
    for (int pass = 0; pass < Passes && (pass < MinPass || kept > MAX_WINNERS); pass++) {
      const int shift = (RADIX_PASSES_PER_KEY - pass - 1) * 32 / RADIX_PASSES_PER_WORD;
      const int prev = (RADIX_PASSES_PER_KEY - pass) * 32 / RADIX_PASSES_PER_WORD;
      constexpr int raw_start = RADIX_PASSES_PER_WORD + 1;  // After the score digits and the parent.
      int* dest = state + STATE_HISTOGRAMS + (Raw ? (pass + raw_start) % RADIX_PASSES_PER_KEY : pass) * RADIX_BINS;
      if constexpr (Raw) {
        // Clear the score and parent bins only when the raw passes wrap around.
        if (pass >= RADIX_PASSES_PER_KEY - raw_start) {
          for (int i = first; i < RADIX_BINS; i += stride)
            dest[i] = 0;
          phase = segment_sync(state, phase, ctas);
        }
      }
      if (Raw || pass > 0) {
        reset_hist(hist);
        const uint64_t mask = pass ? ~uint64_t{0} << prev : 0;
        const int digit_mask = (1 << (prev - shift)) - 1;
        for (int i = first; i < n; i += stride) {
          auto key = keys[i];
          if constexpr (Raw) {
            if (key < lower || key > upper) continue;
            key = raw_key(raw[i], key);
          }
          if ((key & mask) == prefix) add_hist(hist, static_cast<int>(key >> shift) & digit_mask);
        }
        publish(hist, dest);
        phase = segment_sync(state, phase, ctas);
      }
      int equal;
      const int digit = choose(dest, need, equal, hist, aux);
      prefix |= static_cast<uint64_t>(digit) << shift;
      kept = width - need + equal;
    }
    return prefix;
  }
};

template <bool Raw, int MinPass = 2>
SGL_DEVICE int select_topk(
    int* state,
    uint64_t* winners,
    const uint64_t* keys,
    const uint32_t* raw,
    uint32_t* raw_winners,
    int* hist,
    int* aux,
    int n,
    int width,
    int& phase,
    int row_size = 0,
    CTAGroup ctas = {}) {
  publish(hist, state + STATE_HISTOGRAMS);
  phase = segment_sync(state, phase, ctas);
  if (n < 0) n = state[STATE_CANDIDATE_COUNT];
  const int first = ctas.rank * THREADS_PER_CTA + threadIdx.x;
  const int stride = ctas.size * THREADS_PER_CTA;
  const Radix r{state, hist, aux, keys, raw, n, width, ctas};
  int need = width, kept = width;
  auto cutoff = r.refine<MinPass, Raw ? RADIX_PASSES_PER_WORD : RADIX_PASSES_PER_KEY>(phase, need, kept);
  uint64_t top = 0, raw_cutoff = 0;
  if constexpr (Raw) {
    if (kept > MAX_WINNERS) {
      // Isolate the boundary parent before breaking its ties by raw value.
      int* dest = state + STATE_HISTOGRAMS + RADIX_PASSES_PER_WORD * RADIX_BINS;
      reset_hist(hist);
      for (int i = first; i < n; i += stride) {
        const auto key = keys[i];
        if ((key >> 32) == (cutoff >> 32)) {
          const uint32_t parent = ~static_cast<uint32_t>(key) / static_cast<uint32_t>(row_size);
          add_hist(hist, RADIX_BINS - 1 - parent);
        }
      }
      publish(hist, dest);
      phase = segment_sync(state, phase, ctas);
      int equal;
      const int digit = choose(dest, need, equal, hist, aux);
      kept = width - need + equal;
      top = cutoff | ~static_cast<uint32_t>((RADIX_BINS - 1 - digit) * row_size);
      cutoff = top - (row_size - 1);
      raw_cutoff = r.refine<0, RADIX_PASSES_PER_KEY, true>(phase, need, kept, cutoff, top);
    }
  }
  for (int i = first; i < n; i += stride) {
    const auto key = keys[i];
    if (key < cutoff) continue;
    if constexpr (Raw) {
      if (key <= top && raw_key(raw[i], key) < raw_cutoff) continue;
    }
    const int pos = atomicAdd(state + STATE_WINNER_COUNT, 1);
    if (pos < kept) {
      winners[pos] = key;
      if constexpr (Raw) raw_winners[pos] = raw[i];
    }
  }
  phase = segment_sync(state, phase, ctas);
  return kept;
}

}  // namespace sglang::beam
