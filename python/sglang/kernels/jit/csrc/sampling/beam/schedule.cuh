// SPDX-License-Identifier: Apache-2.0
#pragma once

// Trie execution paths. R = num_requests, X = gridDim.x.
// Stage  Request storage  Grid    Request scheduling                         Candidate generation
// D0     Inline           (X, R)  Rectangular, X CTAs per request           -
// D0     Device table     (X, R)  Rectangular, X CTAs per request           -
// D1/D2  Inline           (X, R)  Rectangular, X CTAs per request           CTAPerRow
// D1/D2  Inline           (X, R)  Rectangular, X CTAs per request           WarpPerRow
// D1/D2  Device table     (X, 1)  Flat, width-weighted groups (R <= X)      CTAPerRow
// D1/D2  Device table     (X, 1)  Queue, one CTA per active request (R > X) CTAPerRow
//
// Python computes the group boundaries in mega/trie.py. See params.cuh for
// their storage and trie_jit.cuh for the grid and WarpPerRow launch conditions.

#include <cuda/atomic>

#include "workspace.cuh"

namespace sglang::beam {

// Rank and size within the CTAs cooperating on one request. Membership stays
// fixed through the last barrier for that request. A grid row is the default group.
struct CTAGroup {
  int32_t rank = static_cast<int32_t>(blockIdx.x);
  int32_t size = static_cast<int32_t>(gridDim.x);
};

// Each request starts at round 1 with zero arrivals. All CTAs in the group
// visit the same rounds in order. Each contributes one arrival per round,
// so the counter never needs resetting between barriers. A lone CTA uses
// only the block barriers.
SGL_DEVICE int cta_group_sync(
    int* selection_state,  // [RADIX_STATE_I32_COUNT] for this request
    int barrier_round,
    CTAGroup ctas = {}) {
  __syncthreads();
  if (threadIdx.x == 0 && ctas.size > 1) {
    cuda::atomic_ref<int, cuda::thread_scope_device> arrivals(selection_state[STATE_BARRIER_ARRIVALS]);
    arrivals.fetch_add(1, cuda::memory_order_acq_rel);
    while (arrivals.load(cuda::memory_order_acquire) < ctas.size * barrier_round) {
    }
  }
  __syncthreads();
  return barrier_round + 1;
}

// Device-table decode partitions gridDim.x CTAs by consecutive group boundaries.
// Example for widths [512, 1024, 2048] and offsets [0, 2, 5, 10]
// CTA IDs    | 0 1 | 2 3 4 | 5 6 7 8 9 |
// Request    |  0  |   1   |     2     |
// When requests outnumber CTAs, each CTA starts with one request and claims more from the queue.
SGL_DEVICE int32_t locate_request(
    const int64_t* cta_group_offsets,  // [min(num_requests, gridDim.x) + 1] boundaries in CTA units
    int32_t num_requests,
    CTAGroup& ctas) {
  const int32_t cta = blockIdx.x;
  const int32_t cta_capacity = gridDim.x;
  int32_t lo = 0, hi = min(num_requests, cta_capacity);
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
  return lo;
}

// Only single-CTA groups can claim more work. The first gridDim.x requests
// are already assigned. Request 0's queue counter counts subsequent claims.
SGL_DEVICE int32_t claim_next_request(
    int32_t* selection_state  // [num_requests, RADIX_STATE_I32_COUNT] shared across the grid
) {
  __shared__ int32_t next_request_idx;
  const int32_t cta_capacity = gridDim.x;
  if (threadIdx.x == 0) next_request_idx = cta_capacity + atomicAdd(selection_state + STATE_NEXT_REQUEST, 1);
  // Publish the index, then wait for every thread to read it before reuse.
  __syncthreads();
  const int32_t request_idx = next_request_idx;
  __syncthreads();
  return request_idx;
}

}  // namespace sglang::beam
