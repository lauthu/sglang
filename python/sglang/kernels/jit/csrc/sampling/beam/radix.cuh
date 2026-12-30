// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/warp.cuh>

#include <cuda/atomic>

#include "lse.cuh"
#include <cooperative_groups.h>

namespace sglang::beam {

// All spans below are contiguous, indexed in elements and non-null unless
// marked optional. Each request owns disjoint global slices for a selection
// round. Each CTA reuses its own shared scratch between passes.

// Rank and size within the CTAs cooperating on one request. A rectangular
// grid uses each grid row as a group. Persistent decode supplies its own bounds.
struct CTAGroup {
  int32_t rank = static_cast<int32_t>(blockIdx.x);
  int32_t size = static_cast<int32_t>(gridDim.x);
};

// Phase 0 synchronizes the grid after initialization. Later phases are request-local.
// Single CTA | block barriers only
// Multi-CTA  | one arrival per CTA per phase, wait for ctas.size * phase arrivals
// STATE_BARRIER_ARRIVALS accumulates across phases so requests can refine independently.
SGL_DEVICE int segment_sync(int* selection_state, int phase, CTAGroup ctas = {}) {
  if (phase == 0) {
    cooperative_groups::this_grid().sync();
  } else {
    __syncthreads();
    if (threadIdx.x == 0 && ctas.size > 1) {
      cuda::atomic_ref<int, cuda::thread_scope_device> arrivals(selection_state[STATE_BARRIER_ARRIVALS]);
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

// Merging K1 tiles gives (peak, log of the shifted sum) over the full vocabulary.
SGL_DEVICE uint32_t compute_score_key(float logit, float2 normalizer, float parent_score) {
  return sortable(__fadd_rn(parent_score, __fsub_rn(__fsub_rn(logit, normalizer.x), normalizer.y)));
}

SGL_DEVICE float decode_sortable(uint32_t sortable_bits) {
  return __uint_as_float(sortable_bits & 0x80000000u ? sortable_bits ^ 0x80000000u : ~sortable_bits);
}
SGL_DEVICE uint64_t combine_key_bits(uint32_t high_bits, uint64_t low_bits) {
  return (uint64_t{high_bits} << 32) | static_cast<uint32_t>(low_bits);
}
// Inverting the logical ID gives smaller IDs priority in descending key order.
SGL_DEVICE uint64_t pack_candidate_key(uint32_t primary_key, int flat_id) {
  return combine_key_bits(primary_key, ~static_cast<uint32_t>(flat_id));
}

// One warp ranks a retained key. Decode orders by cumulative score descending,
// parent ID ascending, original logit descending, then child code ascending.
template <bool UseLogitTieBreak>
SGL_DEVICE int winner_rank(
    const uint64_t* winner_score_keys,
    int retained_count,
    int winner_idx,
    const uint32_t* winner_logit_keys,
    int codebook_size) {
  const auto winner_score_key = winner_score_keys[winner_idx];
  // Rounding can collapse different logits to the same cumulative score.
  // For a tied score and parent, pair the original logit key with the same ~flat_id.
  uint64_t parent_key_max = 0, parent_key_min = 0, tie_break_key = 0;
  if constexpr (UseLogitTieBreak) {
    parent_key_max =
        winner_score_key + ((~static_cast<uint32_t>(winner_score_key)) % static_cast<uint32_t>(codebook_size));
    parent_key_min = parent_key_max - (codebook_size - 1);
    tie_break_key = combine_key_bits(winner_logit_keys[winner_idx], winner_score_key);
  }
  int num_ahead = 0;
  for (int i = device::get_lane_id(); i < retained_count; i += 32) {
    const auto other_score_key = winner_score_keys[i];
    bool ahead = other_score_key > winner_score_key;
    if constexpr (UseLogitTieBreak) {
      if (other_score_key >= parent_key_min && other_score_key <= parent_key_max)
        ahead = combine_key_bits(winner_logit_keys[i], other_score_key) > tie_break_key;
    }
    num_ahead += ahead;
  }
  return device::warp::reduce_sum<32>(num_ahead);
}

SGL_DEVICE void reset_histogram(int* cta_histogram) {
#pragma unroll
  for (int j = 0; j < RADIX_BINS; j += THREADS_PER_CTA)
    cta_histogram[threadIdx.x + j] = 0;
  __syncthreads();
}
SGL_DEVICE int first_digit(uint32_t primary_key) {
  return primary_key >> (32 - RADIX_DIGIT_BITS);
}
SGL_DEVICE void count_digit(int* cta_histogram, int digit) {
  atomicAdd(cta_histogram + digit, 1);
}

// Accumulate CTA counts into this pass's global histogram. The group
// barrier makes the counts visible before the cutoff scan.
SGL_DEVICE void publish_histogram(int* cta_histogram, int* pass_histogram) {
  __syncthreads();
#pragma unroll
  for (int j = 0; j < RADIX_BINS; j += THREADS_PER_CTA) {
    const int i = threadIdx.x + j;
    if (cta_histogram[i]) atomicAdd(pass_histogram + i, cta_histogram[i]);
  }
}

// Scan bins in descending digit order. Only the cutoff bin may need another pass.
// | higher digits (keep) | cutoff bin (keep all for now) | lower digits (discard) |
// remaining_k becomes the 1-based rank within the cutoff bin.
SGL_DEVICE int choose_cutoff_digit(
    const int* pass_histogram, int& remaining_k, int& cutoff_bin_count, int* cta_histogram, int* scan_scratch) {
  constexpr int bins_per_thread = RADIX_BINS / THREADS_PER_CTA;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = device::get_lane_id();
#pragma unroll
  for (int j = 0; j < RADIX_BINS; j += THREADS_PER_CTA)
    cta_histogram[tid + j] = pass_histogram[RADIX_BINS - 1 - tid - j];
  __syncthreads();
  int counts[bins_per_thread], thread_count = 0;  // This thread's consecutive bins from the reversed histogram.
#pragma unroll
  for (int j = 0; j < bins_per_thread; j++) {
    counts[j] = cta_histogram[bins_per_thread * tid + j];
    thread_count += counts[j];
  }
  const int warp_prefix_sum = device::warp::inclusive_sum(thread_count, lane);
  if (lane == 31) scan_scratch[warp] = warp_prefix_sum;
  __syncthreads();
  int count_before = warp_prefix_sum - thread_count;
#pragma unroll
  for (int j = 0; j < WARPS_PER_CTA; j++)
    if (warp > j) count_before += scan_scratch[j];
  if (count_before < remaining_k && remaining_k <= count_before + thread_count) {
    int local_rank = remaining_k - count_before;
#pragma unroll
    for (int j = 0; j < bins_per_thread; j++) {
      if (local_rank > 0 && local_rank <= counts[j]) {
        scan_scratch[AUX_CUTOFF_DIGIT] = RADIX_BINS - 1 - (bins_per_thread * tid + j);
        scan_scratch[AUX_REMAINING_K] = local_rank;
        scan_scratch[AUX_CUTOFF_BIN_COUNT] = counts[j];
      }
      local_rank -= counts[j];
    }
  }
  __syncthreads();
  remaining_k = scan_scratch[AUX_REMAINING_K];
  cutoff_bin_count = scan_scratch[AUX_CUTOFF_BIN_COUNT];
  return scan_scratch[AUX_CUTOFF_DIGIT];
}

// All CTAs in a request scan the same combined histogram and agree on the cutoff prefix.
struct Radix {
  int* selection_state;                  // Global [RADIX_STATE_I32_COUNT] counters, histograms and barrier.
  int* cta_histogram;                    // Shared [RADIX_BINS] counts by digit.
  int* scan_scratch;                     // Shared [CTA_AUX_I32_COUNT] scan scratch.
  const uint64_t* candidate_score_keys;  // Global [candidate_count] packed keys in slot order.
  const uint32_t* candidate_logit_keys;  // Global [candidate_count] logit keys in matching slots, null at D0.
  int candidate_count, beam_width;       // Candidate count and requested top-k.
  CTAGroup ctas;

  // The producer counts the first primary digit. A shared prefix can cover distinct scores.
  // After MinPasses, stop if retained_count <= MAX_WINNERS. MaxPasses caps this stage.
  template <int MinPasses, int MaxPasses, bool RefineByLogit = false>
  SGL_DEVICE uint64_t
  refine(int& phase, int& remaining_k, int& retained_count, uint64_t parent_key_min = 0, uint64_t parent_key_max = 0)
      const {
    const int thread_offset = ctas.rank * THREADS_PER_CTA + threadIdx.x;
    const int thread_stride = ctas.size * THREADS_PER_CTA;
    uint64_t radix_prefix = 0;
#pragma unroll 1
    for (int pass = 0; pass < MaxPasses && (pass < MinPasses || retained_count > MAX_WINNERS); pass++) {
      const int shift = (RADIX_PASSES_PER_64_BITS - pass - 1) * 32 / RADIX_PASSES_PER_32_BITS;
      const int prefix_shift = (RADIX_PASSES_PER_64_BITS - pass) * 32 / RADIX_PASSES_PER_32_BITS;
      constexpr int logit_pass_start = RADIX_PASSES_PER_32_BITS + 1;  // After the score digits and the parent.
      int* pass_histogram = selection_state + STATE_HISTOGRAMS +
                            (RefineByLogit ? (pass + logit_pass_start) % RADIX_PASSES_PER_64_BITS : pass) * RADIX_BINS;
      if constexpr (RefineByLogit) {
        // Clear recycled score and parent bins when the logit passes wrap around.
        if (pass >= RADIX_PASSES_PER_64_BITS - logit_pass_start) {
          for (int i = thread_offset; i < RADIX_BINS; i += thread_stride)
            pass_histogram[i] = 0;
          phase = segment_sync(selection_state, phase, ctas);
        }
      }
      if (RefineByLogit || pass > 0) {
        reset_histogram(cta_histogram);
        const uint64_t prefix_mask = pass ? ~uint64_t{0} << prefix_shift : 0;
        const int digit_mask = (1 << (prefix_shift - shift)) - 1;
        for (int i = thread_offset; i < candidate_count; i += thread_stride) {
          auto radix_key = candidate_score_keys[i];
          if constexpr (RefineByLogit) {
            if (radix_key < parent_key_min || radix_key > parent_key_max) continue;
            radix_key = combine_key_bits(candidate_logit_keys[i], radix_key);
          }
          if ((radix_key & prefix_mask) == radix_prefix)
            count_digit(cta_histogram, static_cast<int>(radix_key >> shift) & digit_mask);
        }
        publish_histogram(cta_histogram, pass_histogram);
        phase = segment_sync(selection_state, phase, ctas);
      }
      int cutoff_bin_count;
      const int digit = choose_cutoff_digit(pass_histogram, remaining_k, cutoff_bin_count, cta_histogram, scan_scratch);
      radix_prefix |= static_cast<uint64_t>(digit) << shift;
      // beam_width - remaining_k keys are already ahead. Retain the entire cutoff bin too.
      retained_count = beam_width - remaining_k + cutoff_bin_count;
    }
    return radix_prefix;
  }
};

// Global histogram rows in pass order. Early exit can skip trailing passes.
// D0    | logit [0,1,2] | ~child_code [3,4,5] |
// D1/D2 | score [0,1,2] | reversed parent ID [3] | logit [4,5,0] | ~flat_id [1,2,3] |
// Decode refines only the cutoff score by parent, then only the cutoff parent by logit and ID.
// Each recycled row is cleared before reuse. The final barrier publishes unsorted keys for exact ranking.
template <bool UseLogitTieBreak, int MinPasses = 2>
SGL_DEVICE int select_topk(
    int* selection_state,                  // Global [RADIX_STATE_I32_COUNT] for this request.
    uint64_t* winner_score_keys,           // Global [MAX_WINNERS] unsorted cutoff survivors.
    const uint64_t* candidate_score_keys,  // Global [candidate_count] packed keys.
    const uint32_t* candidate_logit_keys,  // Global [candidate_count] sortable logits, null at D0.
    uint32_t* winner_logit_keys,           // Global [MAX_WINNERS] in winner slot order, null at D0.
    int* cta_histogram,                    // Shared [RADIX_BINS] seeded by the producer.
    int* scan_scratch,                     // Shared [CTA_AUX_I32_COUNT] for the cutoff scan.
    int candidate_count,
    int beam_width,
    int& phase,
    int codebook_size = 0,
    CTAGroup ctas = {}) {
  publish_histogram(cta_histogram, selection_state + STATE_HISTOGRAMS);
  phase = segment_sync(selection_state, phase, ctas);
  // Decode passes -1 until the first histogram barrier publishes the compacted count.
  if (candidate_count < 0) candidate_count = selection_state[STATE_CANDIDATE_COUNT];
  const int thread_offset = ctas.rank * THREADS_PER_CTA + threadIdx.x;
  const int thread_stride = ctas.size * THREADS_PER_CTA;
  const Radix radix{
      selection_state,
      cta_histogram,
      scan_scratch,
      candidate_score_keys,
      candidate_logit_keys,
      candidate_count,
      beam_width,
      ctas};
  int remaining_k = beam_width, retained_count = beam_width;
  auto key_cutoff = radix.refine<MinPasses, UseLogitTieBreak ? RADIX_PASSES_PER_32_BITS : RADIX_PASSES_PER_64_BITS>(
      phase, remaining_k, retained_count);
  uint64_t parent_key_max = 0, logit_cutoff = 0;
  if constexpr (UseLogitTieBreak) {
    if (retained_count > MAX_WINNERS) {
      // Reverse parent IDs so the descending scan visits smaller parent IDs first.
      int* pass_histogram = selection_state + STATE_HISTOGRAMS + RADIX_PASSES_PER_32_BITS * RADIX_BINS;
      reset_histogram(cta_histogram);
      for (int i = thread_offset; i < candidate_count; i += thread_stride) {
        const auto candidate_score_key = candidate_score_keys[i];
        if ((candidate_score_key >> 32) == (key_cutoff >> 32)) {
          const uint32_t parent_id = ~static_cast<uint32_t>(candidate_score_key) / static_cast<uint32_t>(codebook_size);
          count_digit(cta_histogram, RADIX_BINS - 1 - parent_id);
        }
      }
      publish_histogram(cta_histogram, pass_histogram);
      phase = segment_sync(selection_state, phase, ctas);
      int cutoff_bin_count;
      const int digit = choose_cutoff_digit(pass_histogram, remaining_k, cutoff_bin_count, cta_histogram, scan_scratch);
      retained_count = beam_width - remaining_k + cutoff_bin_count;
      parent_key_max = key_cutoff | ~static_cast<uint32_t>((RADIX_BINS - 1 - digit) * codebook_size);
      key_cutoff = parent_key_max - (codebook_size - 1);
      logit_cutoff = radix.refine<0, RADIX_PASSES_PER_64_BITS, true>(
          phase, remaining_k, retained_count, key_cutoff, parent_key_max);
    }
  }
  for (int i = thread_offset; i < candidate_count; i += thread_stride) {
    const auto candidate_score_key = candidate_score_keys[i];
    if (candidate_score_key < key_cutoff) continue;
    if constexpr (UseLogitTieBreak) {
      if (candidate_score_key <= parent_key_max &&
          combine_key_bits(candidate_logit_keys[i], candidate_score_key) < logit_cutoff)
        continue;
    }
    const int winner_slot = atomicAdd(selection_state + STATE_WINNER_COUNT, 1);
    if (winner_slot < retained_count) {
      winner_score_keys[winner_slot] = candidate_score_key;
      if constexpr (UseLogitTieBreak) winner_logit_keys[winner_slot] = candidate_logit_keys[i];
    }
  }
  phase = segment_sync(selection_state, phase, ctas);
  return retained_count;
}

}  // namespace sglang::beam
