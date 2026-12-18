// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cuda/atomic>

#include <cooperative_groups.h>
#include <cstdint>

namespace sglang::single_beam {

using Key = uint64_t;
constexpr int kBlock = 256;
constexpr int kBins = 2048;
constexpr int kMaxGroups = 8;
// Two lengths, six histograms, padding for aligned keys and one barrier counter.
constexpr int kStateSize = 4 + 6 * kBins;

// A cooperative launch keeps all CTAs resident. Only initialization needs
// the entire grid: requests may take different radix passes or EOS branches.
// After that, synchronize the CTAs of one request (one row of the grid).
struct Segment {
  const uint32_t blocks;
  uint32_t* arrivals;
  uint32_t target;

  __device__ explicit Segment(uint32_t* state) : blocks(gridDim.x), arrivals(state + kStateSize - 1), target(0) {}

  SGL_DEVICE void sync() {
    if (gridDim.y == 1 || target == 0) {
      cooperative_groups::this_grid().sync();
      target = blocks;
      return;
    }
    // A monotone count avoids resetting a barrier while other CTAs still
    // read it. The acquire/release chain publishes every CTA's prior writes.
    __syncthreads();
    if (threadIdx.x == 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> count(*arrivals);
      count.fetch_add(1, cuda::memory_order_acq_rel);
      while (count.load(cuda::memory_order_acquire) < target) {
        __nanosleep(32);
      }
    }
    __syncthreads();
    target += blocks;
  }
};

struct Shared {
  union {
    uint32_t hist[kBins];
    Key order[kBins];
  };
  float2 warp[8];
  int32_t offset;
  uint32_t totals[8], digit, need, equal;
};

SGL_DEVICE uint32_t sortable(float x) {
  const uint32_t k = __float_as_uint(x);
  return (k >> 31) ? ~k : k ^ 0x80000000u;
}

SGL_DEVICE float decode(uint32_t k) {
  return __uint_as_float((k >> 31) ? k ^ 0x80000000u : ~k);
}

SGL_DEVICE void reset_hist(Shared& s) {
#pragma unroll
  for (int i = threadIdx.x; i < kBins; i += kBlock)
    s.hist[i] = 0;
  __syncthreads();
}

SGL_DEVICE void publish(Shared& s, uint32_t* hist) {
  __syncthreads();
#pragma unroll
  for (int i = threadIdx.x; i < kBins; i += kBlock) {
    const uint32_t n = s.hist[i];
    if (n) atomicAdd(hist + i, n);
  }
}

// A descending prefix scan assigns a unique lane to the boundary bin. All
// blocks in the segment independently choose the same digit, avoiding a second
// global synchronization to broadcast it.
SGL_DEVICE void choose(const uint32_t* hist, uint32_t need, Shared& s) {
  static_assert(kBlock == 256 && kBins == 8 * kBlock);
  const int t = threadIdx.x, lane = device::get_lane_id(), warp = t / 32;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    s.hist[t + k * kBlock] = hist[kBins - 1 - (t + k * kBlock)];
  __syncthreads();
  uint32_t cnt[8], total = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    cnt[k] = s.hist[8 * t + k];
    total += cnt[k];
  }
  uint32_t sum = total;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const uint32_t step = __shfl_up_sync(0xffffffffu, sum, d);
    if (lane >= d) sum += step;
  }
  if (lane == 31) s.totals[warp] = sum;
  __syncthreads();
  uint32_t before = sum - total;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    if (w < warp) before += s.totals[w];
  if (before < need && need <= before + total) {
    uint32_t n = need - before;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (n && n <= cnt[k]) {
        s.digit = kBins - 1 - (8 * t + k);
        s.need = n;
        s.equal = cnt[k];
        n = 0;
      } else if (n)
        n -= cnt[k];
    }
  }
  __syncthreads();
}

// state contains the compact length, the winner count (initially zero), and
// six histograms. The producer computes the first histogram while generating
// keys. All blocks in a segment must reach this point, including blocks with no inputs.
// Returns an unsorted superset of the top w containing at most kBins keys.
template <int kMinPass = 2>
SGL_DEVICE uint32_t
select_topk(Segment& grid, const Key* keys, Key* winners, uint32_t* state, int32_t n, uint32_t w, Shared& s) {
  const int first = blockIdx.x * kBlock + threadIdx.x, stride = gridDim.x * kBlock;
  grid.sync();
  if (n < 0) n = static_cast<int32_t>(state[0]);

  uint32_t need = w, kept = w;
  Key cutoff = 0;
  // Descend through the sortable score, then the inverted flat index if the
  // boundary tie is too big. Unique indices guarantee termination at 64 bits.
  constexpr int shifts[] = {53, 42, 32, 21, 10, 0};
#pragma unroll 1
  for (int pass = 0; pass < 6; ++pass) {
    const int shift = shifts[pass];
    uint32_t* h = state + 2 + pass * kBins;
    if (pass) {
      reset_hist(s);
      const int previous = shifts[pass - 1];
      const Key mask = ~Key(0) << previous;
      const uint32_t digit_mask = (1u << (previous - shift)) - 1;
      for (int i = first; i < n; i += stride) {
        const Key k = keys[i];
        if ((k & mask) == cutoff) atomicAdd(s.hist + ((k >> shift) & digit_mask), 1u);
      }
      publish(s, h);
      grid.sync();
    }
    choose(h, need, s);
    cutoff |= Key(s.digit) << shift;
    need = s.need;
    kept = w - need + s.equal;
    if (pass + 1 >= kMinPass && kept <= kBins) break;
  }
  for (int i = first; i < n; i += stride) {
    const Key k = keys[i];
    if (k >= cutoff) {
      const uint32_t pos = atomicAdd(state + 1, 1u);
      if (pos < kept) winners[pos] = k;
    }
  }
  grid.sync();
  return kept;
}

}  // namespace sglang::single_beam
