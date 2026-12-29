// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "native_row_norm.cuh"

namespace sglang::beam {

// Offsets count 64-bit words within one request. Candidate keys and winners
// precede one float2 per normalization task and two int32 radix states.
// Decode appends uint32 raw keys for candidates and winners. Each task covers
// one prefill step or one parent. Capacity fits tile keys or expanded tokens.
struct VocabWorkspace {
  int32_t tiles, tasks, tile_count, tile_target, capacity;
  int32_t norms, state, raw, words;

  SGL_DEVICE_HOST constexpr VocabWorkspace(int32_t vocab, int32_t width, int32_t target, bool first)
      : tiles((vocab + VOCAB_TILE - 1) / VOCAB_TILE),
        tasks(first ? (vocab + NATIVE_STEP - 1) / NATIVE_STEP : width),
        tile_count(first ? tiles : width * tiles),
        tile_target(target < tile_count ? target : tile_count),
        capacity(tile_count > tile_target * VOCAB_TILE ? tile_count : tile_target * VOCAB_TILE),
        norms(capacity + MAX_WINNERS),
        state(norms + tasks),
        raw(state + 2 * RADIX_STATE_WORDS),
        words(raw + (first ? 0 : (norms + 1) / 2)) {}
};

SGL_DEVICE float vocab_value(uint64_t key) {
  const auto uk = static_cast<uint32_t>(key >> 32);
  return uk <= 1 ? -CUDART_INF_F : decode(uk);
}

// Only source addresses use the padded pitch. Flat IDs always use the logical vocabulary.
template <typename T, typename Params, typename Request>
SGL_DEVICE const T* vocab_row(const Params& p, const Request& req, int32_t row) {
  const int64_t physical = row == 0 ? req.leader : req.tail + row - 1;
  return static_cast<const T*>(p.logits) + physical * p.logit_pitch;
}

template <int Lanes, typename Params, typename Request>
SGL_DEVICE void copy_vocab_kv(const Params& p, const Request& req, int32_t pos, int32_t parent, int32_t lane) {
  auto* dest = req.table + req.kv_rows[pos] * p.kv_pitch;
  for (int32_t j = lane; j < p.kv_len; j += Lanes) {
    const int32_t slot = p.old_kv[(req.offset + parent) * p.kv_len + j];
    p.new_kv[(req.offset + pos) * p.kv_len + j] = slot;
    dest[j] = slot;
  }
}

template <bool ParallelKV, int Lanes = 1, typename Params, typename Request>
SGL_DEVICE void write_vocab(const Params& p, const Request& req, int32_t pos, uint64_t key, int32_t lane = 0) {
  const int32_t flat = key ? static_cast<int32_t>(~static_cast<uint32_t>(key)) : 0;
  const int32_t parent = flat / p.vocab_size;
  if (lane == 0) {
    const int64_t dst = req.offset + pos;
    p.tokens[dst] = flat % p.vocab_size;
    p.parents[dst] = parent;
    p.scores[dst] = key ? vocab_value(key) : 0.f;
  }
  if (!ParallelKV && pos < req.width && p.kv_len > 0) {
    copy_vocab_kv<Lanes>(p, req, pos, parent, lane);
  }
}

SGL_DEVICE bool is_stop(const int64_t* stops, int32_t count, int32_t token) {
  int32_t lo = 0, hi = count;
  while (lo < hi) {
    const int32_t mid = lo + (hi - lo) / 2;
    if (stops[mid] < token) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < count && stops[lo] == token;
}

// Stable partition through the W-th survivor. The remaining ranked keys are ignored.
template <bool ParallelKV, typename Params, typename Request>
SGL_DEVICE void route_stops(const Params& p, const Request& req, const uint64_t* keys, int32_t* aux, int32_t limit) {
  const int32_t t = threadIdx.x;
  const int32_t lane = device::get_lane_id();
  const int32_t width = static_cast<int32_t>(req.width);
  // write_vocab adds req.offset again, so finished outputs start at total_width + 2 * offset.
  const int32_t fin_base = p.total_width + static_cast<int32_t>(req.offset);
  int32_t survivors = 0;
  for (int32_t base = 0; base < limit && survivors < width; base += THREADS_PER_CTA) {
    const int32_t pos = base + t;
    const bool valid = pos < limit;
    const uint64_t key = valid ? keys[pos] : 0;
    const bool eos = valid && is_stop(
                                  req.stops,
                                  static_cast<int32_t>(req.stop_count),
                                  static_cast<int32_t>(~static_cast<uint32_t>(key)) % p.vocab_size);
    const uint32_t mask = __ballot_sync(0xffffffffu, valid && !eos);
    if (lane == 0) aux[t / 32] = __popc(mask);
    __syncthreads();
    int32_t before = survivors + __popc(mask & ((1u << lane) - 1));
#pragma unroll
    for (int i = 0; i < WARPS_PER_CTA; ++i) {
      if (i < t / 32) before += aux[i];
      survivors += aux[i];
    }
    if (valid && before < width) {
      write_vocab<ParallelKV>(p, req, eos ? fin_base + pos - before : before, key);
      if (!eos && before + 1 == width) aux[AUX_FINISHED_COUNT] = pos + 1 - width;
    }
    __syncthreads();
  }
  const int32_t finished = survivors >= width ? aux[AUX_FINISHED_COUNT] : 2 * width - survivors;
  for (int32_t i = survivors + t; i < width; i += THREADS_PER_CTA)
    write_vocab<ParallelKV>(p, req, i, 0);
  for (int32_t i = finished + t; i < 2 * width; i += THREADS_PER_CTA)
    write_vocab<ParallelKV>(p, req, fin_base + i, 0);
  if (t == 0) {
    p.counts[blockIdx.y] = min(survivors, width);
    p.counts[blockIdx.y + gridDim.y] = finished;
  }
}

// Each grid row handles one request. Target two CTAs per SM to leave registers for native_norm.
// Rank tile maxima first, then select tokens inside the winning tiles. A tile
// outside the top K already has K tokens ahead of it under the same tie order.
// The two radix rounds reuse candidate storage but keep separate histograms to avoid an extra barrier.
template <typename T, bool First, int Vec, bool Partial, bool Table, bool ParallelKV>
__global__ __launch_bounds__(THREADS_PER_CTA, 2) void vocab_kernel(const __grid_constant__ VocabParams<Table> p) {
  __shared__ int32_t hist[RADIX_BINS];
  __shared__ int32_t aux[CTA_AUX_INTS];
  __shared__ float warp[WARPS_PER_CTA];
  __shared__ uint32_t partial[Vec == 1 ? NATIVE_ITEMS * WARPS_PER_CTA : 1];

  const int32_t block = blockIdx.x;
  const int32_t blocks = gridDim.x;
  const int32_t t = threadIdx.x;
  const int32_t lane = device::get_lane_id();
  const int32_t first = block * THREADS_PER_CTA + t;
  const int32_t stride = blocks * THREADS_PER_CTA;
  const auto& req = p.request(blockIdx.y);
  const int32_t width = static_cast<int32_t>(req.width);
  const int32_t vocab = p.vocab_size;
  const int32_t target = req.stop_count ? 2 * width : width;
  const VocabWorkspace layout(vocab, width, target, First);
  const int32_t tiles = layout.tiles, tasks = layout.tasks, tile_target = layout.tile_target;
  auto* keys = p.scratch + req.scratch_offset;
  auto* winners = keys + layout.capacity;
  auto* norms = reinterpret_cast<float2*>(keys + layout.norms);
  auto* state = reinterpret_cast<int32_t*>(keys + layout.state);
  auto* raw = First ? nullptr : reinterpret_cast<uint32_t*>(keys + layout.raw);
  auto* raw_winners = First ? nullptr : raw + layout.capacity;
  for (int32_t i = first; i < 2 * RADIX_STATE_INTS; i += stride)
    state[i] = 0;
  reset_hist(hist);

  for (int32_t task = block; task < tasks; task += blocks) {
    const int32_t row = First ? 0 : task;
    if constexpr (!First) {
      for (int32_t j = t; j < p.kv_len; j += THREADS_PER_CTA) {
        p.old_kv[(req.offset + row) * p.kv_len + j] = req.table[req.kv_rows[row] * p.kv_pitch + j];
      }
    }
    const T* logits = vocab_row<T>(p, req, row);
    const float2 norm = native_norm<T, First, Vec, Partial>(logits, vocab, task, warp, partial, keys + row * tiles);
    if (t == 0) norms[task] = norm;
    const int32_t start = First ? task * TILES_PER_STEP : 0;
    const int32_t end = First ? min(tiles, start + TILES_PER_STEP) : tiles;
    for (int32_t i = start + t; i < end; i += THREADS_PER_CTA) {
      const int32_t idx = row * tiles + i;
      uint32_t uk = static_cast<uint32_t>(keys[idx] >> 32);
      if constexpr (!First) {
        raw[idx] = uk;
        uk = score_key(decode(uk), norm, req.prior[row]);
      }
      keys[idx] = pack(uk, idx);
      add_hist(hist, first_digit(uk));
    }
  }

  // Publish cleared state, normalization pairs and the KV snapshot before
  // any remap. Subsequent barriers involve only the CTAs for this request.
  int32_t phase = segment_sync(state, 0);
  if constexpr (First) {
    // D0 ranks raw logits. Fold its step pairs between existing barriers.
    if (first == 0) finish_prefill_norm(norms, tasks);
  }
  const int32_t ntiles = select_topk<!First, First ? 1 : 2>(
      state, winners, keys, raw, raw_winners, hist, aux, layout.tile_count, tile_target, phase, tiles);

  // One warp expands each winning tile. Padding sorts below real tokens, even -inf.
  reset_hist(hist);
  for (int32_t i = first / 32; i < ntiles; i += stride / 32) {
    const int32_t rank = ntiles == tile_target ? i : winner_rank<!First>(winners, ntiles, i, raw_winners, tiles);
    if (rank >= tile_target) continue;
    const int32_t tile = static_cast<int32_t>(~static_cast<uint32_t>(winners[i]));
    const int32_t row = First ? 0 : tile / tiles;
    const T* logits = vocab_row<T>(p, req, row);
    const int32_t base = (tile - row * tiles) * VOCAB_TILE;
#pragma unroll
    for (int j = 0; j < VOCAB_TILE; j += 32) {
      const int32_t col = base + lane + j;
      const int32_t dst = rank * VOCAB_TILE + lane + j;
      if (col < vocab) {
        const float z = device::cast<float>(logits[col]);
        uint32_t uk = raw_logit_key(z);
        if constexpr (!First) {
          raw[dst] = uk;
          uk = score_key(z, norms[row], req.prior[row]);
        }
        uk = max(uk, 1u);
        keys[dst] = pack(uk, row * vocab + col);
        add_hist(hist, first_digit(uk));
      } else {
        keys[dst] = 0;
      }
    }
  }

  state += RADIX_STATE_INTS;
  phase = 1;
  const int32_t ntokens = select_topk<!First>(
      state, winners, keys, raw, raw_winners, hist, aux, tile_target * VOCAB_TILE, target, phase, vocab);
  for (int32_t i = first / 32; i < ntokens; i += stride / 32) {
    const int32_t rank = winner_rank<!First>(winners, ntokens, i, raw_winners, vocab);
    if constexpr (!First && !ParallelKV) {
      // The whole warp knows the rank. Mixed batches still route every request through counts.
      if (!p.counts) {
        if (rank < target) write_vocab<false, device::kWarpSize>(p, req, rank, winners[i], lane);
        continue;
      }
    }
    if (lane == 0 && rank < target) {
      uint64_t key = winners[i];
      if constexpr (First) {
        // Normalize after ranking so large priors cannot round distinct logits into ties.
        key = raw_key(score_key(vocab_value(key), norms[0], req.prior[0]), key);
      }
      if (ParallelKV || p.counts) {
        keys[rank] = key;
      } else {
        write_vocab<false>(p, req, rank, key);
      }
    }
  }
  if (ParallelKV || p.counts) {
    phase = segment_sync(state, phase);
    if (block == 0) route_stops<ParallelKV>(p, req, keys, aux, target);
    if constexpr (ParallelKV) {
      // Publish all W parent IDs, including the padded slots that inherit row zero.
      segment_sync(state, phase);
      for (int32_t i = first / device::kWarpSize; i < width; i += stride / device::kWarpSize) {
        copy_vocab_kv<device::kWarpSize>(p, req, i, static_cast<int32_t>(p.parents[req.offset + i]), lane);
      }
    }
  }
}

}  // namespace sglang::beam
