// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::beam {

// CUDA execution.
constexpr int THREADS_PER_CTA = 256;
constexpr int WARPS_PER_CTA = THREADS_PER_CTA / 32;

// Logits per thread, per reduction step and per vocabulary tile.
constexpr int NATIVE_ITEMS = 64;
constexpr int NATIVE_STEP = THREADS_PER_CTA * NATIVE_ITEMS;
constexpr int VOCAB_TILE = 128;
constexpr int TILES_PER_STEP = NATIVE_STEP / VOCAB_TILE;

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

// Global state for one request and selection round, in int32 elements.
// | candidates | winners | histograms[passes][bins] | queue | arrivals |
// The first two slots count compacted candidates and reserved winner slots.
// Each pass owns RADIX_BINS entries. Raw tie breaks may recycle a histogram
// after clearing it and synchronizing the request. The grid shares only
// request zero's queue counter. Arrivals accumulate until this round ends.
constexpr int STATE_CANDIDATE_COUNT = 0;
constexpr int STATE_WINNER_COUNT = STATE_CANDIDATE_COUNT + 1;
constexpr int STATE_HISTOGRAMS = STATE_WINNER_COUNT + 1;
constexpr int STATE_NEXT_REQUEST = STATE_HISTOGRAMS + RADIX_PASSES_PER_KEY * RADIX_BINS;
constexpr int STATE_BARRIER_ARRIVALS = STATE_NEXT_REQUEST + 1;
constexpr int RADIX_STATE_INTS = STATE_BARRIER_ARRIVALS + 1;
static_assert(RADIX_STATE_INTS % 2 == 0);
constexpr int RADIX_STATE_WORDS = RADIX_STATE_INTS / 2;

// Python allocates one contiguous int64 scratch tensor per launch. The views
// below borrow global memory until the kernel completes on the launch stream.
// Inputs (logits and K1 stats), packed outputs and KV snapshots live separately.
// All *_offset and total_words values count 64-bit words from the view's base.
// Pointer arithmetic after a cast counts elements of the pointed-to type.
// Views are contiguous, row-major and non-null unless marked otherwise.

// Trie partitions the launch by field. R = num_requests, W = total_width,
// M = MAX_WINNERS, K = candidate_slots. The host computes the layout once.
//
// D0     | state | winners | keys | [partial_max | partial_sum] per request |
// D1/D2  | state | winners | keys | raw | raw_winners | optional 32-bit pad |
//
// Each request owns one state row and one winner row. D0 has K = R * codes.
// Its two partial arrays each have THREADS_PER_CTA slots indexed by blockIdx.x.
// Decode has K = W * key_stride, with the same candidate index in keys and
// raw. Only round the combined raw arrays, so raw_winners can start mid-word.
struct TrieWorkspaceView {
  int32_t* state;         // [R, RADIX_STATE_INTS]
  uint64_t* winners;      // [R, M] high 32 bits score key, low 32 bits inverted flat ID
  uint64_t* keys;         // [K] D0 row per request, decode span per request
  float* partial;         // [R, 2, THREADS_PER_CTA] D0 only, else null
  uint32_t* raw;          // [K] sortable raw logits on decode, else null
  uint32_t* raw_winners;  // [R, M] decode only, else null
};

struct TrieWorkspaceLayout {
  int32_t key_stride;  // Decode slots per beam, including the padding allowance.
  int64_t candidate_slots;
  int64_t winners_offset, keys_offset;
  int64_t partial_offset, raw_offset;  // The unused region has offset zero.
  int64_t total_words;

  constexpr TrieWorkspaceLayout(int64_t num_requests, int64_t total_width, int32_t codes, int32_t degree, bool first)
      : key_stride(first || codes < degree + 2 ? codes : degree + 2),
        candidate_slots((first ? num_requests : total_width) * key_stride),
        winners_offset(num_requests * RADIX_STATE_WORDS),
        keys_offset(winners_offset + num_requests * MAX_WINNERS),
        partial_offset(first ? keys_offset + candidate_slots : 0),
        raw_offset(first ? 0 : keys_offset + candidate_slots),
        total_words(
            first ? partial_offset + num_requests * THREADS_PER_CTA
                  : raw_offset + (candidate_slots + num_requests * MAX_WINNERS + 1) / 2) {}

  // base [total_words] spans the entire launch. Only bind the active tail.
  TrieWorkspaceView view(uint64_t* base) const {
    TrieWorkspaceView ws;
    ws.state = reinterpret_cast<int32_t*>(base);
    ws.winners = base + winners_offset;
    ws.keys = base + keys_offset;
    ws.partial = partial_offset ? reinterpret_cast<float*>(base + partial_offset) : nullptr;
    ws.raw = raw_offset ? reinterpret_cast<uint32_t*>(base + raw_offset) : nullptr;
    ws.raw_winners = ws.raw ? ws.raw + candidate_slots : nullptr;
    return ws;
  }
};

// Vocab partitions the launch by request. Python stores the start of each
// slice in scratch_offset. Each CTA computes the same layout for its request.
//
// | keys | winners | norms | tile_state | token_state | raw | raw_winners |
// Each slice starts with K = max(tile_count, tile_target * VOCAB_TILE)
// candidate slots, M = MAX_WINNERS winner slots and tasks float2 pairs.
// Prefill has one parent and one task per NATIVE_STEP logits (round up).
// Decode has width parents and one task per parent. tile_count is the
// number of tiles across parents, tile_target = min(tile_count, target).
// target is width, doubled for this request when stop_count is nonzero.
// The two uint32 regions exist only on decode and share one final rounding.
// Tile selection publishes winners before expansion overwrites the tile keys.
// Token selection reuses winners after the request barrier. Separate
// states keep the second histogram independent of the first round's barriers.
struct VocabWorkspaceView {
  uint64_t* keys;         // [K] tile keys, expanded token keys, then sorted keys for stop routing
  uint64_t* winners;      // [M] packed winners from the current round
  float2* norms;          // [tasks] prefill step pairs or one (peak, log mass) per decode parent
  int32_t* tile_state;    // [RADIX_STATE_INTS] tile round, both rows [2, RADIX_STATE_INTS] during clear
  uint32_t* raw;          // [K] sortable raw logits on decode, else null
  uint32_t* raw_winners;  // [M] raw winner keys on decode, else null

  // [RADIX_STATE_INTS] second row. Compute its address when token selection
  // starts so the pointer need not stay live across the tile round.
  SGL_DEVICE_HOST int32_t* token_state() const {
    return tile_state + RADIX_STATE_INTS;
  }
};

struct VocabWorkspaceLayout {
  bool prefill;
  int32_t tiles, tasks, tile_count, tile_target, candidate_slots;
  int32_t winners_offset, norms_offset, tile_state_offset, token_state_offset, raw_offset, total_words;

  SGL_DEVICE_HOST constexpr VocabWorkspaceLayout(int32_t vocab, int32_t width, int32_t target, bool first)
      : prefill(first),
        tiles((vocab + VOCAB_TILE - 1) / VOCAB_TILE),
        tasks(first ? (vocab + NATIVE_STEP - 1) / NATIVE_STEP : width),
        tile_count(first ? tiles : width * tiles),
        tile_target(target < tile_count ? target : tile_count),
        candidate_slots(tile_count > tile_target * VOCAB_TILE ? tile_count : tile_target * VOCAB_TILE),
        winners_offset(candidate_slots),
        norms_offset(winners_offset + MAX_WINNERS),
        tile_state_offset(norms_offset + tasks),
        token_state_offset(tile_state_offset + RADIX_STATE_WORDS),
        raw_offset(token_state_offset + RADIX_STATE_WORDS),
        total_words(raw_offset + (first ? 0 : (candidate_slots + MAX_WINNERS + 1) / 2)) {}

  // base [total_words] starts at this request's scratch_offset. On prefill
  // raw_offset is the end of the slice and neither raw array is present.
  SGL_DEVICE_HOST VocabWorkspaceView view(uint64_t* base) const {
    VocabWorkspaceView ws;
    ws.keys = base;
    ws.winners = base + winners_offset;
    ws.norms = reinterpret_cast<float2*>(base + norms_offset);
    ws.tile_state = reinterpret_cast<int32_t*>(base + tile_state_offset);
    ws.raw = prefill ? nullptr : reinterpret_cast<uint32_t*>(base + raw_offset);
    ws.raw_winners = prefill ? nullptr : ws.raw + candidate_slots;
    return ws;
  }
};

// Static shared memory per Trie CTA, in declaration order. The union occupies
// max(sizeof(hist), sizeof(order)) bytes. The tail adds 2 * WARPS_PER_CTA floats
// and CTA_AUX_INTS + 1 int32s.
// | hist / order | warp | aux | base |
// D0 and decode with a request table reuse hist as order after the cutoff
// barrier. Inline single-row decode shares the kernel but leaves order unused.
// Multi-row partials and the persistent queue broadcast stay local to their
// specializations in trie.cuh. Neither extends the common allocation.
template <bool CacheWinners>
struct TrieSharedStorage {
  union {
    int32_t hist[RADIX_BINS];                        // [RADIX_BINS] per-pass histogram
    uint64_t order[CacheWinners ? MAX_WINNERS : 1];  // [MAX_WINNERS] rank cache when enabled, unused otherwise
  };
  float warp[2 * WARPS_PER_CTA];  // [WARPS_PER_CTA, 2] decode pairs, D0 uses the first WARPS_PER_CTA scalars
  int32_t aux[CTA_AUX_INTS];      // [CTA_AUX_INTS] warp sums and cutoff fields
  int32_t base;                   // D0 padding code or decode candidate reservation
};

// Static shared memory per Vocab CTA. vocab_kernel declares each array
// separately so the compiler can place them independently. Packing these
// arrays into a single object changes register allocation on SM90/100/120.
// There are no fixed offsets between arrays. All indices count 4-byte elements.
//
// | hist | aux | warp | + scalar loads only | partial |
// Common size = RADIX_BINS + CTA_AUX_INTS + WARPS_PER_CTA elements.
// Both rounds reuse hist after reset and aux after the scan. After ranking,
// the routing CTA reuses aux for survivor counts. The step reduction
// releases warp and partial before the next step can overwrite them.
struct VocabSharedStorage {
  using Histogram = int32_t[RADIX_BINS];  // Per-pass counts by radix digit.
  using Aux = int32_t[CTA_AUX_INTS];      // Scan/cutoff or EOS routing.
  using Warp = float[WARPS_PER_CTA];      // One normalization partial per warp.

  // Scalar loads use [NATIVE_ITEMS, WARPS_PER_CTA] tile maxima. The unused
  // one-element placeholder on vector paths is eliminated by the compiler.
  template <int Vec>
  using Partial = uint32_t[Vec == 1 ? NATIVE_ITEMS * WARPS_PER_CTA : 1];
};

}  // namespace sglang::beam
