// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/once.h>

#include <sgl_kernel/type.cuh>

#include <tvm/ffi/container/array.h>

#include "single_beam.cuh"
#include "single_beam_radix.cuh"
#include "single_beam_row_norm.cuh"
#include <algorithm>

namespace sglang::single_beam {

constexpr int kTile = 128;
constexpr int kVocab = kTile * kNumTiles;
static_assert(kBlock == kReductionThreads && 2 * kTile <= kNumTiles);

struct VocabParams {
  const void* __restrict__ logits;
  const float2* __restrict__ stats;
  const float* __restrict__ cum;
  const int64_t* __restrict__ stop;
  const int64_t* __restrict__ kv_rows;
  int32_t* table;
  int32_t* old_kv;
  int32_t* new_kv;
  int64_t* tokens;
  int64_t* parents;
  int64_t* counts;
  float* scores;
  Key* scratch;
  int64_t pitch;
  int32_t width, mode, nstop, kv_len;
  int32_t leader, tail, fin_base;
};

// Each y-slice reads its own descriptor directly from kernel parameters.
// One physical projection can supply multiple independent decode buckets.
struct VocabBatch {
  VocabParams groups[kMaxGroups];
  int32_t vocab, tiles;
};

template <bool kNative = false>
SGL_DEVICE uint32_t score_key(float z, float2 norm, float prior) {
  // Keep the native subtract-subtract-add sequence even for fully masked
  // rows. The staged CuTe path explicitly maps masked candidates to -inf.
  if constexpr (kNative) return sortable(__fadd_rn(prior, __fsub_rn(__fsub_rn(z, norm.x), norm.y)));
  const float score = z == -CUDART_INF_F || prior == -CUDART_INF_F
                          ? -CUDART_INF_F
                          : __fadd_rn(prior, __fsub_rn(__fsub_rn(z, norm.x), norm.y));
  return sortable(score);
}

template <bool kNative>
SGL_DEVICE int32_t winner_rank(const Key* winners, int32_t kept, int idx, RawOrder raw) {
  const Key mine = winners[idx];
  Key row_top = 0, row_bottom = 0, mine_raw = 0;
  if constexpr (kNative) {
    // All keys with my score and parent form one contiguous interval.
    row_top = mine + (~static_cast<uint32_t>(mine) % raw.row_size);
    row_bottom = row_top - (raw.row_size - 1);
    mine_raw = raw_key(raw.winners[idx], mine);
  }
  int32_t greater = 0;
#pragma unroll 4
  for (int i = device::get_lane_id(); i < kept; i += 32) {
    const Key other = winners[i];
    bool ahead = other > mine;
    if constexpr (kNative) {
      if (other >= row_bottom && other <= row_top) ahead = raw_key(raw.winners[i], other) > mine_raw;
    }
    greater += ahead;
  }
  return __reduce_add_sync(0xffffffffu, greater);
}

SGL_DEVICE void write_winner(const VocabParams& p, int pos, Key key, int vocab) {
  const int flat = key ? static_cast<int>(~static_cast<uint32_t>(key)) : 0;
  const int row = flat / vocab;
  const uint32_t uk = key >> 32;
  p.tokens[pos] = flat % vocab;
  p.parents[pos] = row;
  p.scores[pos] = key ? (uk <= 1 ? -CUDART_INF_F : decode(uk)) : 0.f;
  if (pos < p.width) {
    for (int j = 0; j < p.kv_len; ++j) {
      const int32_t slot = p.old_kv[row * p.kv_len + j];
      p.new_kv[pos * p.kv_len + j] = slot;
      p.table[p.kv_rows[pos] * p.pitch + j] = slot;
    }
  }
}

SGL_DEVICE bool is_stop(const VocabParams& p, Key key, int vocab) {
  const int token = static_cast<int>(~static_cast<uint32_t>(key)) % vocab;
  int lo = 0, hi = p.nstop;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (p.stop[mid] < token)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < p.nstop && p.stop[lo] == token;
}

// Count only the prefix through the W-th survivor. A stop's finished slot
// equals its rank minus the number of earlier survivors, even across chunks.
SGL_DEVICE void route_stops(const VocabParams& p, Shared& s, int vocab) {
  const int t = threadIdx.x, lane = device::get_lane_id();
  const int w = p.width;
  int survivors = 0;
  // A stop-free group sharing a batch with EOS-enabled groups still
  // writes its counts and zero-pads its reserved finished slots.
  const int limit = p.nstop ? 2 * w : w;
  for (int base = 0; base < limit; base += kBlock) {
    const int pos = base + t;
    const bool valid = pos < limit;
    const Key key = valid ? p.scratch[pos] : 0;
    const bool stop = valid && is_stop(p, key, vocab);
    const uint32_t live = __ballot_sync(0xffffffffu, valid && !stop);
    if (lane == 0) s.totals[t / 32] = __popc(live);
    __syncthreads();
    int before = survivors + __popc(live & ((1u << lane) - 1));
#pragma unroll
    for (int i = 0; i < kBlock / 32; ++i) {
      if (i < t / 32) before += s.totals[i];
      survivors += s.totals[i];
    }
    // A vectorized load of totals can also read the adjacent offset.
    // Finish all warp scans before the W-th survivor writes that word.
    __syncthreads();
    if (valid && before < w) {
      write_winner(p, stop ? p.fin_base + pos - before : before, key, vocab);
      if (!stop && before + 1 == w) s.offset = pos + 1 - w;
    }
    __syncthreads();
    if (survivors >= w) break;
  }
  const int finished = survivors < w ? 2 * w - survivors : s.offset;
  survivors = min(survivors, w);
  for (int i = survivors + t; i < w; i += kBlock)
    write_winner(p, i, 0, vocab);
  for (int i = finished + t; i < 2 * w; i += kBlock)
    write_winner(p, p.fin_base + i, 0, vocab);
  if (!t) {
    p.counts[0] = survivors;
    p.counts[gridDim.y] = finished;
  }
}

// _VocabRowStatsKernel reduces four strided logits per lane, then a warp
// per tile. A separate warp can replay the original eight per-warp chains
// over those independent summaries, preserving their exact rounding order.
template <typename T>
SGL_DEVICE float2 raw_tile(const T* logits, int tile, int vocab, int mode) {
  float2 v = make_float2(-CUDART_INF_F, 0.f);
#pragma unroll
  for (int j = device::get_lane_id(); j < kTile; j += 32) {
    const int col = tile * kTile + j;
    if (col < vocab) v = merge_pair(v, make_float2(device::cast<float>(logits[col]), 1.f), mode % 2 ? 2 : 0);
  }
  return butterfly<5>(v, mode / 2 % 3);
}

SGL_DEVICE void raw_norm(const float2* stats, int tiles, int mode, float2* out) {
  const int lane = device::get_lane_id();
  float2 v = make_float2(-CUDART_INF_F, 0.f);
  if (lane < 8) {
    for (int i = lane; i < tiles; i += 8)
      v = merge_pair(v, stats[i], mode / 6 % 3);
  }
  v = butterfly<3>(v, mode / 18);
  if (!lane) *out = make_float2(v.x, v.x == -CUDART_INF_F ? 0.f : __logf(v.y));
}

// Calibration rows isolate one reduction level at a time. Three probes
// suffice even though each of the four levels can contract independently.
template <typename T>
__global__ void raw_probe_kernel(const T* logits, float2* out) {
  constexpr int kProbeTiles = 9;
  __shared__ float2 stats[kProbeTiles];
  const int digit = blockIdx.y;
  const int mode = digit % 2 + (2 + 6 + 18) * digit;
  const T* input = logits + blockIdx.x * kProbeTiles * kTile;
  for (int i = threadIdx.x / 32; i < kProbeTiles; i += 8) {
    const float2 v = raw_tile(input, i, kProbeTiles * kTile, mode);
    if (device::get_lane_id() == 0) stats[i] = v;
  }
  __syncthreads();
  if (threadIdx.x < 32) raw_norm(stats, kProbeTiles, mode, out + digit * gridDim.x + blockIdx.x);
}

template <typename T>
void raw_probe(tvm::ffi::TensorView logits, tvm::ffi::TensorView out) {
  using namespace host;
  SymbolicDevice device;
  SymbolicSize rows{"rows"};
  TensorMatcher({rows, 9 * kTile})
      .with_device<kDLGPU>(device)
      .with_dtype<T>()
      .ensure_alignment(alignof(T))
      .verify(logits);
  TensorMatcher({3, rows, 2}).with_dtype<float>().with_device(device).ensure_alignment(8).verify(out);
  CHECK_HOST(rows.unwrap() > 0 && rows.unwrap() <= 4096);
  LaunchKernel(dim3(static_cast<uint32_t>(rows.unwrap()), 3), kBlock, device.unwrap())(
      raw_probe_kernel<T>, static_cast<const T*>(logits.data_ptr()), static_cast<float2*>(out.data_ptr()));
}

template <typename T, bool kDefault, bool kFirst, bool kNative>
__global__
__launch_bounds__(kBlock, kNative ? 2 : 4) void single_beam_vocab_kernel(const __grid_constant__ VocabBatch batch) {
  const auto& p = batch.groups[blockIdx.y];
  __shared__ Shared s;
  const int t = threadIdx.x, lane = device::get_lane_id();
  const int first = blockIdx.x * kBlock + t, stride = gridDim.x * kBlock;
  const int width = p.width, target = p.nstop ? 2 * width : width;
  const int tiles = kDefault ? kNumTiles : batch.tiles;
  const int vocab = kDefault ? kVocab : batch.vocab;
  const int rows = kFirst ? 1 : width;
  const int tile_count = rows * tiles;
  const int tile_target = kDefault ? target : min(target, tile_count);
  // A small vocabulary can need more scratch in the token round.
  Key* keys = p.scratch;
  const int capacity = kDefault ? tile_count : max(tile_count, kTile * tile_target);
  Key* winners = keys + capacity;
  auto* norms = reinterpret_cast<float2*>(winners + kBins);
  auto* raw_stats = norms + rows;
  auto* state = reinterpret_cast<uint32_t*>(raw_stats + (kFirst ? tiles : 0));
  Segment grid(state);
  RawOrder raw{};
  if constexpr (kNative) {
    auto* values = state + 2 * kStateSize;
    raw = {values, values + capacity, tiles};
  }

  // Two independent histograms allow the second selection to consume the
  // first one's output without another grid barrier for scratch reuse.
  for (int i = first; i < 2 * kStateSize; i += stride)
    state[i] = 0;
  reset_hist(s);
  const auto* logits = static_cast<const T*>(p.logits);
  if constexpr (kFirst) {
    const auto* input = logits + static_cast<int64_t>(p.leader) * vocab;
    for (int i = first / 32; i < tiles; i += stride / 32) {
      const float2 v = raw_tile(input, i, vocab, p.mode);
      if (lane == 0) {
        raw_stats[i] = v;
        const uint32_t uk = sortable(v.x);
        keys[i] = (Key(uk) << 32) | ~static_cast<uint32_t>(i);
        atomicAdd(s.hist + (uk >> 21), 1u);
      }
    }
  } else {
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
      const int input_row = beam_input_row(p, row);
      for (int j = t; j < p.kv_len; j += kBlock)
        p.old_kv[row * p.kv_len + j] = p.table[p.kv_rows[row] * p.pitch + j];
      float2 norm;
      if constexpr (kNative) {
        // Reproduce row_logsumexp on the model's unmodified logits. The
        // maxima occupy the same scratch as the first round of radix keys.
        norm = legacy_row_norm(logits + int64_t(input_row) * vocab, vocab, s.warp, keys + row * tiles);
      } else {
        norm = reduce_row(p.stats + int64_t(input_row) * tiles, s.warp, p.mode, tiles);
      }
      if (!t) norms[row] = norm;
      const float prior = p.cum[row];
      for (int i = t; i < tiles; i += kBlock) {
        const uint32_t id = row * tiles + i;
        const float m = kNative ? decode(keys[id] >> 32) : p.stats[int64_t(input_row) * tiles + i].x;
        const uint32_t uk = score_key<kNative>(m, norm, prior);
        if constexpr (kNative) raw.values[id] = sortable(m);
        keys[id] = (Key(uk) << 32) | ~id;
        atomicAdd(s.hist + (uk >> 21), 1u);
      }
    }
  }
  grid.sync();
  publish(s, state + 2);
  if (kFirst && first < 32) raw_norm(raw_stats, tiles, p.mode, norms);
  const int ntiles = select_topk<2, kNative>(grid, keys, winners, state, tile_count, tile_target, s, raw);

  // The histogram threshold can over-collect the boundary bin. Rank only
  // when needed. Each kept tile is expanded by a warp into 128 token keys.
  reset_hist(s);
  for (int i = first / 32; i < ntiles; i += stride / 32) {
    const Key tile = winners[i];
    const int rank = ntiles == tile_target ? i : winner_rank<kNative>(winners, ntiles, i, raw);
    if (rank >= tile_target) continue;
    const uint32_t id = ~static_cast<uint32_t>(tile);
    const int row = id / tiles;
    const int input_row = beam_input_row(p, row);
    const auto* input = logits + static_cast<int64_t>(input_row) * vocab;
    const float2 norm = norms[row];
    const float prior = p.cum[row];
#pragma unroll
    for (int j = lane; j < kTile; j += 32) {
      const int col = (id % tiles) * kTile + j;
      if (!kDefault && col >= vocab) {
        // Padding must sort below every real token, including -inf.
        keys[rank * kTile + j] = 0;
        continue;
      }
      const float z = device::cast<float>(input[col]);
      const uint32_t uk = max(kFirst ? sortable(z) : score_key<kNative>(z, norm, prior), 1u);
      if constexpr (kNative) raw.values[rank * kTile + j] = sortable(z);
      // The original flat index is the last tie breaker.
      const uint32_t flat = kDefault ? id * kTile + j : row * vocab + col;
      keys[rank * kTile + j] = (Key(uk) << 32) | ~flat;
      atomicAdd(s.hist + (uk >> 21), 1u);
    }
  }
  state += kStateSize;
  publish(s, state + 2);
  if constexpr (kNative) raw.row_size = vocab;
  const int ntokens = select_topk<2, kNative>(grid, keys, winners, state, tile_target * kTile, target, s, raw);
  for (int i = first / 32; i < ntokens; i += stride / 32) {
    Key key = winners[i];
    const int rank = winner_rank<kNative>(winners, ntokens, i, raw);
    if (lane == 0 && rank < target) {
      // A single prefill parent shares a normalizer. Apply it only after
      // ranking so FP32 rounding cannot turn distinct logits into ties.
      if constexpr (kFirst) {
        const uint32_t uk = key >> 32;
        const float z = uk <= 1 ? -CUDART_INF_F : decode(uk);
        key = (Key(score_key(z, norms[0], p.cum[0])) << 32) | static_cast<uint32_t>(key);
      }
      if (p.counts)
        keys[rank] = key;
      else
        write_winner(p, rank, key, vocab);
    }
  }
  if (p.counts) {
    grid.sync();
    if (blockIdx.x == 0) route_stops(p, s, vocab);
  }
}

template <typename T>
const T* vocab_group_data(const tvm::ffi::Tensor& tensor, int64_t size, host::SymbolicDevice& device) {
  host::TensorMatcher({size}).with_dtype<T>().with_device(device).verify(tensor);
  CHECK_HOST(tensor.byte_offset() % alignof(T) == 0);
  return static_cast<const T*>(host::pointer::offset(tensor.data_ptr(), tensor.byte_offset()));
}

template <typename T, bool kDefault, bool kFirst, bool kNative>
bool select_vocab(
    tvm::ffi::TensorView logits,
    tvm::ffi::Optional<tvm::ffi::TensorView> stats,
    const tvm::ffi::Array<tvm::ffi::Tensor> cum,
    const tvm::ffi::Array<tvm::ffi::Tensor> stops,
    tvm::ffi::Optional<tvm::ffi::TensorView> table,
    const tvm::ffi::Array<tvm::ffi::Tensor> kv_rows,
    tvm::ffi::Optional<tvm::ffi::TensorView> kv,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView scores,
    tvm::ffi::TensorView scratch,
    const tvm::ffi::Array<int64_t> layout,
    int64_t leaders,
    int64_t mode) {
  using namespace host;
  static_assert(!kFirst || (!kDefault && !kNative));
  constexpr int kFields = 5;
  CHECK_HOST(layout.size() > 0 && layout.size() <= kMaxGroups * kFields && layout.size() % kFields == 0);
  const int32_t groups = static_cast<int32_t>(layout.size() / kFields);
  SymbolicDevice device;
  CHECK_HOST(cum.size() == groups && stops.size() <= groups && mode >= 0 && mode < (kFirst ? 54 : 27));
  CHECK_HOST(stats.has_value() == (!kFirst && !kNative) && !(kFirst && kv.has_value()));
  CHECK_HOST(kv_rows.size() == (kv.has_value() ? groups : 0));
  TensorMatcher({-1, -1}).with_device<kDLGPU>(device).with_dtype<T>().ensure_alignment(alignof(T)).verify(logits);
  const int64_t rows = logits.size(0), vocab = logits.size(1);
  CHECK_HOST(vocab >= 2 && vocab <= INT32_MAX && (!kDefault || vocab == kVocab));
  if constexpr (kNative) {
    CHECK_HOST(vocab > 8192 && vocab <= INT32_MAX / 2 && std::bit_cast<uintptr_t>(logits.data_ptr()) % 16 == 0);
  }
  const int64_t tiles = (vocab + kTile - 1) / kTile;
  int64_t w = 0, workspace = 0;
  int64_t offsets[kMaxGroups];
  for (int32_t g = 0; g < groups; ++g) {
    const int64_t width = layout[g * kFields];
    const int64_t parents = kFirst ? 1 : width;
    CHECK_HOST(width > 1 && width <= (kFirst ? kBins : 256) && parents * vocab <= INT32_MAX);
    const int64_t target = layout[g * kFields + 3] ? 2 * width : width;
    CHECK_HOST(target <= kBins && target <= parents * vocab);
    const int64_t count = parents * tiles;
    offsets[g] = workspace;
    const int64_t capacity = std::max(count, kTile * std::min(count, target));
    workspace += capacity + parents + kBins + kStateSize + (kFirst ? tiles : 0);
    if constexpr (kNative) workspace += (capacity + kBins + 1) / 2;
    w += width;
  }
  CHECK_HOST(groups <= leaders && rows <= INT32_MAX);
  CHECK_HOST(kFirst ? leaders == rows : (leaders < rows && w <= rows));
  if (stats.has_value())
    TensorMatcher({rows, tiles}).with_dtype<int64_t>().with_device(device).ensure_alignment(8).verify(stats.value());
  TensorMatcher({workspace}).with_dtype<int64_t>().with_device(device).ensure_alignment(8).verify(scratch);
  const bool has_stop = stops.size() > 0;
  if (kv.has_value()) {
    CHECK_HOST(table.has_value());
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(table.value());
    TensorMatcher({2, w, -1}).with_dtype<int32_t>().with_device(device).verify(kv.value());
    CHECK_HOST(table.value().size(0) >= w && kv.value().size(2) > 0 && kv.value().size(2) <= 256);
  }
  const int64_t n = has_stop ? 3 * w : w;
  TensorMatcher({2 * n + 2 * groups}).with_dtype<int64_t>().with_device(device).verify(out);
  TensorMatcher({n}).with_dtype<float>().with_device(device).verify(scores);
  VocabBatch batch{};
  batch.tiles = static_cast<int32_t>(tiles);
  batch.vocab = static_cast<int32_t>(vocab);
  int32_t max_width = 0;
  int64_t offset = 0, stop_index = 0;
  for (int32_t g = 0; g < groups; ++g) {
    auto& p = batch.groups[g];
    const int64_t width = layout[g * kFields];
    const int64_t leader = layout[g * kFields + 1];
    const int64_t tail = layout[g * kFields + 2];
    const int64_t len = layout[g * kFields + 3];
    const int64_t kv_start = layout[g * kFields + 4];
    CHECK_HOST(leader >= 0 && leader < leaders && tail >= 0);
    CHECK_HOST(kFirst ? tail == 0 : tail <= rows - leaders - (width - 1));
    CHECK_HOST(len >= 0 && len <= INT32_MAX);
    p.width = static_cast<int32_t>(width);
    max_width = std::max(max_width, p.width);
    p.leader = static_cast<int32_t>(leader);
    p.tail = static_cast<int32_t>(leaders + tail);
    p.mode = static_cast<int32_t>(mode);
    p.logits = logits.data_ptr();
    if (stats.has_value()) p.stats = static_cast<const float2*>(stats.value().data_ptr());
    p.cum = vocab_group_data<float>(cum[g], kFirst ? 1 : width, device);
    p.scratch = static_cast<Key*>(scratch.data_ptr()) + offsets[g];
    p.tokens = static_cast<int64_t*>(out.data_ptr()) + offset;
    p.parents = p.tokens + n;
    p.scores = static_cast<float*>(scores.data_ptr()) + offset;
    if (len) {
      CHECK_HOST(stop_index < stops.size());
      p.stop = vocab_group_data<int64_t>(stops[stop_index++], len, device);
      p.nstop = static_cast<int32_t>(len);
    }
    if (has_stop) {
      // [all W survivors][all 2W finished], relative to this group's survivors.
      p.fin_base = static_cast<int32_t>(w + offset);
      p.counts = static_cast<int64_t*>(out.data_ptr()) + 2 * n + g;
    }
    if (kv.has_value()) {
      p.pitch = table.value().size(1);
      p.kv_len = static_cast<int32_t>(kv.value().size(2));
      CHECK_HOST(kv_start >= 0 && kv_start <= p.pitch - p.kv_len);
      p.table = static_cast<int32_t*>(table.value().data_ptr()) + kv_start;
      p.kv_rows = vocab_group_data<int64_t>(kv_rows[g], width, device);
      p.old_kv = static_cast<int32_t*>(kv.value().data_ptr()) + offset * p.kv_len;
      p.new_kv = p.old_kv + w * p.kv_len;
    }
    offset += width;
  }
  CHECK_HOST(stop_index == stops.size());
  const auto dev = device.unwrap();
  const auto kernel = single_beam_vocab_kernel<T, kDefault, kFirst, kNative>;
  const int32_t limit = init_once(dev.device_id, [=]() { return capacity(kernel, dev); });
  const int32_t blocks = std::min(limit / groups, std::max(32, max_width));
  if (!blocks) return false;
  LaunchKernel(dim3(blocks, groups), kBlock, dev).enable_cooperative()(kernel, batch);
  return true;
}

}  // namespace sglang::single_beam
