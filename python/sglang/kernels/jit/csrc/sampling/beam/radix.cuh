// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/warp.cuh>

#include "lse.cuh"
#include "schedule.cuh"

namespace sglang::beam {

// All spans below are contiguous, indexed in elements and non-null unless
// marked optional. Each group owns disjoint global slices for a selection
// round. Each CTA reuses its own shared scratch between passes.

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

SGL_DEVICE uint64_t pack_root_key(uint32_t logit_key, int child_code) {
  return (uint64_t{logit_key} << 32) | ~static_cast<uint32_t>(child_code);
}

// Decode keys sort in descending unsigned order. Invert each ID within its field.
// | sortable(FP32 cumulative score) 32 | ~parent_id 11 | ~child_code 13 | fallback 1 | unused 7 |
// A parent emits each candidate code once. The fallback flag only affects writeback.
constexpr int CHILD_CODE_BITS = 13;
constexpr int MAX_DECODE_CODES = 1 << CHILD_CODE_BITS;
constexpr int PARENT_ID_SHIFT = 32 - RADIX_DIGIT_BITS;
constexpr int CHILD_CODE_SHIFT = PARENT_ID_SHIFT - CHILD_CODE_BITS;
constexpr uint64_t FALLBACK_MASK = uint64_t{1} << (CHILD_CODE_SHIFT - 1);
static_assert(MAX_WINNERS == (1 << RADIX_DIGIT_BITS) && CHILD_CODE_SHIFT > 0);

SGL_DEVICE uint64_t pack_decode_key(uint32_t score_key, uint32_t parent_id, uint32_t child_code, bool fallback) {
  return (uint64_t{score_key} << 32) | (uint64_t{MAX_WINNERS - 1 - parent_id} << PARENT_ID_SHIFT) |
         (uint64_t{MAX_DECODE_CODES - 1 - child_code} << CHILD_CODE_SHIFT) | (fallback ? FALLBACK_MASK : 0);
}

// One warp ranks a retained key against all unsorted winners.
SGL_DEVICE int winner_rank(
    const uint64_t* winner_score_keys,  // [retained_count], shared for table decode
    int retained_count,
    int winner_idx) {
  const auto winner_score_key = winner_score_keys[winner_idx];
  int num_ahead = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
  // On SM100, four-way unrolling keeps score loads ahead of their comparisons.
#pragma unroll 4
#endif
  for (int i = device::get_lane_id(); i < retained_count; i += 32) {
    num_ahead += winner_score_keys[i] > winner_score_key;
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

// All CTAs in a CTAGroup scan the same combined histogram and agree on the cutoff prefix.
struct Radix {
  int* selection_state;                  // Global [RADIX_STATE_I32_COUNT] counters, histograms and barrier.
  int* cta_histogram;                    // Shared [RADIX_BINS] counts by digit.
  int* scan_scratch;                     // Shared [CTA_AUX_I32_COUNT] scan scratch.
  const uint64_t* candidate_score_keys;  // Global [candidate_count] packed keys in slot order.
  int candidate_count;
  int beam_width;
  CTAGroup ctas;

  // Candidate generation counts the first digit. A shared prefix can cover distinct scores.
  // Stop as soon as the cutoff bucket fits after the required passes.
  template <int MinPasses>
  SGL_DEVICE uint64_t run_passes(int& barrier_round, int& remaining_k, int& retained_count) const {
    const int thread_offset = ctas.rank * THREADS_PER_CTA + threadIdx.x;
    const int thread_stride = ctas.size * THREADS_PER_CTA;
    uint64_t radix_prefix = 0;
#pragma unroll 1
    for (int pass = 0; pass < RADIX_PASSES_PER_64_BITS && (pass < MinPasses || retained_count > MAX_WINNERS); pass++) {
      const int shift = (RADIX_PASSES_PER_64_BITS - pass - 1) * 32 / RADIX_PASSES_PER_32_BITS;
      const int prefix_shift = (RADIX_PASSES_PER_64_BITS - pass) * 32 / RADIX_PASSES_PER_32_BITS;
      int* pass_histogram = selection_state + STATE_HISTOGRAMS + pass * RADIX_BINS;
      if (pass > 0) {
        reset_histogram(cta_histogram);
        const uint64_t prefix_mask = ~uint64_t{0} << prefix_shift;
        const int digit_mask = (1 << (prefix_shift - shift)) - 1;
        for (int i = thread_offset; i < candidate_count; i += thread_stride) {
          const auto radix_key = candidate_score_keys[i];
          if ((radix_key & prefix_mask) == radix_prefix)
            count_digit(cta_histogram, static_cast<int>(radix_key >> shift) & digit_mask);
        }
        publish_histogram(cta_histogram, pass_histogram);
        barrier_round = cta_group_sync(selection_state, barrier_round, ctas);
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
// D1/D2 | score [0,1,2] | reversed parent ID [3] | reversed child code and flag [4,5] |
// The final barrier publishes all unsorted keys for exact ranking.
template <int MinPasses = 2>
SGL_DEVICE int select_topk(
    int* selection_state,                  // Global [RADIX_STATE_I32_COUNT] for this group.
    uint64_t* winner_score_keys,           // Global [MAX_WINNERS] unsorted cutoff survivors.
    const uint64_t* candidate_score_keys,  // Global [candidate_count] packed keys.
    int* cta_histogram,                    // Shared [RADIX_BINS] seeded by the producer.
    int* scan_scratch,                     // Shared [CTA_AUX_I32_COUNT] for the cutoff scan.
    int candidate_count,
    int beam_width,
    CTAGroup ctas = {}) {
  int barrier_round = 1;
  publish_histogram(cta_histogram, selection_state + STATE_HISTOGRAMS);
  barrier_round = cta_group_sync(selection_state, barrier_round, ctas);
  // Decode passes -1 until the first histogram barrier publishes the compacted count.
  if (candidate_count < 0) candidate_count = selection_state[STATE_CANDIDATE_COUNT];
  const int thread_offset = ctas.rank * THREADS_PER_CTA + threadIdx.x;
  const int thread_stride = ctas.size * THREADS_PER_CTA;
  const Radix radix{
      selection_state, cta_histogram, scan_scratch, candidate_score_keys, candidate_count, beam_width, ctas};
  int remaining_k = beam_width, retained_count = beam_width;
  const auto key_cutoff = radix.run_passes<MinPasses>(barrier_round, remaining_k, retained_count);
  for (int i = thread_offset; i < candidate_count; i += thread_stride) {
    const auto candidate_score_key = candidate_score_keys[i];
    if (candidate_score_key < key_cutoff) continue;
    const int winner_slot = atomicAdd(selection_state + STATE_WINNER_COUNT, 1);
    if (winner_slot < retained_count) winner_score_keys[winner_slot] = candidate_score_key;
  }
  cta_group_sync(selection_state, barrier_round, ctas);
  return retained_count;
}

}  // namespace sglang::beam
