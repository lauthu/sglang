// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/once.h>

#include <sgl_kernel/type.cuh>

#include "single_beam.cuh"
#include "single_beam_radix.cuh"
#include <algorithm>

namespace sglang::single_beam {

constexpr int kTile = 128;
constexpr int kVocab = kTile * kNumTiles;
static_assert(kBlock == kReductionThreads && 2 * kTile <= kNumTiles);

struct VocabParams {
  const bf16_t* __restrict__ logits;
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
};

SGL_DEVICE uint32_t score_key(float z, float2 norm, float prior) {
  const float score = z == -CUDART_INF_F || prior == -CUDART_INF_F
                          ? -CUDART_INF_F
                          : __fadd_rn(prior, __fsub_rn(__fsub_rn(z, norm.x), norm.y));
  return sortable(score);
}

SGL_DEVICE int32_t winner_rank(const Key* winners, int32_t kept, Key mine) {
  int32_t greater = 0;
#pragma unroll 4
  for (int i = device::get_lane_id(); i < kept; i += 32)
    greater += winners[i] > mine;
  return __reduce_add_sync(0xffffffffu, greater);
}

SGL_DEVICE void write_winner(const VocabParams& p, int pos, Key key) {
  const int flat = key ? static_cast<int>(~static_cast<uint32_t>(key)) : 0;
  const int row = flat / kVocab;
  const uint32_t uk = key >> 32;
  p.tokens[pos] = flat % kVocab;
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

SGL_DEVICE bool is_stop(const VocabParams& p, Key key) {
  const int token = static_cast<int>(~static_cast<uint32_t>(key)) % kVocab;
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
SGL_DEVICE void route_stops(const VocabParams& p, Shared& s) {
  const int t = threadIdx.x, lane = device::get_lane_id();
  const int w = p.width;
  int survivors = 0;
  for (int base = 0; base < 2 * w; base += kBlock) {
    const int pos = base + t;
    const bool valid = pos < 2 * w;
    const Key key = valid ? p.scratch[pos] : 0;
    const bool stop = valid && is_stop(p, key);
    const uint32_t live = __ballot_sync(0xffffffffu, valid && !stop);
    if (lane == 0) s.totals[t / 32] = __popc(live);
    __syncthreads();
    int before = survivors + __popc(live & ((1u << lane) - 1));
#pragma unroll
    for (int i = 0; i < kBlock / 32; ++i) {
      if (i < t / 32) before += s.totals[i];
      survivors += s.totals[i];
    }
    if (valid && before < w) {
      write_winner(p, stop ? w + pos - before : before, key);
      if (!stop && before + 1 == w) s.offset = pos + 1 - w;
    }
    __syncthreads();
    if (survivors >= w) break;
  }
  const int finished = survivors < w ? 2 * w - survivors : s.offset;
  survivors = min(survivors, w);
  for (int i = survivors + t; i < w; i += kBlock)
    write_winner(p, i, 0);
  for (int i = finished + t; i < 2 * w; i += kBlock)
    write_winner(p, w + i, 0);
  if (!t) {
    p.counts[0] = survivors;
    p.counts[1] = finished;
  }
}

__global__ __launch_bounds__(kBlock, 4) void single_beam_vocab_kernel(VocabParams p) {
  auto grid = cooperative_groups::this_grid();
  __shared__ Shared s;
  const int t = threadIdx.x, lane = device::get_lane_id();
  const int first = blockIdx.x * kBlock + t, stride = gridDim.x * kBlock;
  const int width = p.width, target = p.nstop ? 2 * width : width;
  Key* keys = p.scratch;
  Key* winners = keys + width * kNumTiles;
  auto* norms = reinterpret_cast<float2*>(winners + kBins);
  auto* state = reinterpret_cast<uint32_t*>(norms + width);

  // Two independent histograms allow the second selection to consume the
  // first one's output without another grid barrier for scratch reuse.
  for (int i = first; i < 2 * kStateSize; i += stride)
    state[i] = 0;
  reset_hist(s);
  for (int row = blockIdx.x; row < width; row += gridDim.x) {
    const auto* stats = p.stats + row * kNumTiles;
    for (int j = t; j < p.kv_len; j += kBlock)
      p.old_kv[row * p.kv_len + j] = p.table[p.kv_rows[row] * p.pitch + j];
    const float2 norm = reduce_row(stats, s.warp, p.mode);
    if (!t) norms[row] = norm;
    const float prior = p.cum[row];
    for (int i = t; i < kNumTiles; i += kBlock) {
      const uint32_t uk = score_key(stats[i].x, norm, prior);
      const uint32_t id = row * kNumTiles + i;
      keys[id] = (Key(uk) << 32) | ~id;
      atomicAdd(s.hist + (uk >> 21), 1u);
    }
  }
  grid.sync();
  publish(s, state + 2);
  const int ntiles = select_topk(grid, keys, winners, state, width * kNumTiles, target, s);

  // The histogram threshold can over-collect the boundary bin. Rank only
  // when needed. Each kept tile is expanded by a warp into 128 token keys.
  reset_hist(s);
  for (int i = first / 32; i < ntiles; i += stride / 32) {
    const Key tile = winners[i];
    const int rank = ntiles == target ? i : winner_rank(winners, ntiles, tile);
    if (rank >= target) continue;
    const uint32_t id = ~static_cast<uint32_t>(tile);
    const int row = id / kNumTiles;
    const auto* logits = p.logits + row * kVocab;
    const float2 norm = norms[row];
    const float prior = p.cum[row];
#pragma unroll
    for (int j = lane; j < kTile; j += 32) {
      const float z = __bfloat162float(logits[(id % kNumTiles) * kTile + j]);
      const uint32_t uk = max(score_key(z, norm, prior), 1u);
      // Position ties are broken by the original (parent, token) index.
      keys[rank * kTile + j] = (Key(uk) << 32) | ~(id * kTile + j);
      atomicAdd(s.hist + (uk >> 21), 1u);
    }
  }
  state += kStateSize;
  publish(s, state + 2);
  const int ntokens = select_topk(grid, keys, winners, state, target * kTile, target, s);
  for (int i = first / 32; i < ntokens; i += stride / 32) {
    const Key key = winners[i];
    const int rank = winner_rank(winners, ntokens, key);
    if (lane == 0 && rank < target) {
      if (p.nstop)
        keys[rank] = key;
      else
        write_winner(p, rank, key);
    }
  }
  if (p.nstop) {
    grid.sync();
    if (blockIdx.x == 0) route_stops(p, s);
  }
}

bool select_vocab(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView stats,
    tvm::ffi::TensorView cum,
    tvm::ffi::Optional<tvm::ffi::TensorView> stop,
    tvm::ffi::Optional<tvm::ffi::TensorView> table,
    tvm::ffi::Optional<tvm::ffi::TensorView> kv_rows,
    tvm::ffi::Optional<tvm::ffi::TensorView> kv,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView scores,
    tvm::ffi::TensorView scratch,
    int64_t kv_start,
    int64_t mode) {
  using namespace host;
  SymbolicDevice device;
  TensorMatcher({-1}).with_dtype<float>().with_device<kDLGPU>(device).verify(cum);
  const int64_t w = cum.size(0);
  CHECK_HOST(w > 1 && w <= 256 && 2 * w <= kBins && mode >= 0 && mode < 27);
  TensorMatcher({w, kVocab}).with_dtype<bf16_t>().with_device(device).verify(logits);
  TensorMatcher({w, kNumTiles}).with_dtype<int64_t>().with_device(device).ensure_alignment(8).verify(stats);
  TensorMatcher({w * kNumTiles + kBins + w + kStateSize})
      .with_dtype<int64_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(scratch);
  VocabParams p{};
  p.width = static_cast<int32_t>(w);
  p.mode = static_cast<int32_t>(mode);
  p.logits = static_cast<const bf16_t*>(logits.data_ptr());
  p.stats = static_cast<const float2*>(stats.data_ptr());
  p.cum = static_cast<const float*>(cum.data_ptr());
  p.scratch = static_cast<Key*>(scratch.data_ptr());
  if (stop.has_value()) {
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(stop.value());
    CHECK_HOST(stop.value().size(0) > 0 && stop.value().size(0) <= INT32_MAX);
    p.stop = static_cast<const int64_t*>(stop.value().data_ptr());
    p.nstop = static_cast<int32_t>(stop.value().size(0));
  }
  if (kv.has_value()) {
    CHECK_HOST(table.has_value() && kv_rows.has_value());
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(table.value());
    TensorMatcher({w}).with_dtype<int64_t>().with_device(device).verify(kv_rows.value());
    TensorMatcher({2, w, -1}).with_dtype<int32_t>().with_device(device).verify(kv.value());
    const int64_t len = kv.value().size(2);
    p.pitch = table.value().size(1);
    CHECK_HOST(table.value().size(0) >= w && len > 0 && len <= 256 && kv_start >= 0 && kv_start <= p.pitch - len);
    p.kv_len = static_cast<int32_t>(len);
    p.table = static_cast<int32_t*>(table.value().data_ptr()) + kv_start;
    p.kv_rows = static_cast<const int64_t*>(kv_rows.value().data_ptr());
    p.old_kv = static_cast<int32_t*>(kv.value().data_ptr());
    p.new_kv = p.old_kv + w * len;
  }
  const int64_t n = p.nstop ? 3 * w : w;
  TensorMatcher({2 * n + 2}).with_dtype<int64_t>().with_device(device).verify(out);
  TensorMatcher({n}).with_dtype<float>().with_device(device).verify(scores);
  p.tokens = static_cast<int64_t*>(out.data_ptr());
  p.parents = p.tokens + n;
  p.counts = p.parents + n;
  p.scores = static_cast<float*>(scores.data_ptr());

  const auto dev = device.unwrap();
  const int32_t limit = init_once(dev.device_id, [=]() { return capacity(single_beam_vocab_kernel, dev); });
  if (!limit) return false;
  const int32_t blocks = std::min(limit, std::max(32, p.width));
  LaunchKernel(blocks, kBlock, dev).enable_cooperative()(single_beam_vocab_kernel, p);
  return true;
}

}  // namespace sglang::single_beam
