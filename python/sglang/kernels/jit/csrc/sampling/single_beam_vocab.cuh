// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/once.h>

#include <sgl_kernel/type.cuh>

#include <tvm/ffi/container/array.h>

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
  int32_t leader, tail, fin_base;
};

// Each y-slice reads its own descriptor directly from kernel parameters.
// One physical projection can supply multiple independent decode buckets.
struct VocabBatch {
  VocabParams groups[kMaxGroups];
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
  // A stop-free group sharing a batch with EOS-enabled groups still
  // writes its counts and zero-pads its reserved finished slots.
  const int limit = p.nstop ? 2 * w : w;
  for (int base = 0; base < limit; base += kBlock) {
    const int pos = base + t;
    const bool valid = pos < limit;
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
    // A vectorized load of totals can also read the adjacent offset.
    // Finish all warp scans before the W-th survivor writes that word.
    __syncthreads();
    if (valid && before < w) {
      write_winner(p, stop ? p.fin_base + pos - before : before, key);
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
    write_winner(p, p.fin_base + i, 0);
  if (!t) {
    p.counts[0] = survivors;
    p.counts[gridDim.y] = finished;
  }
}

__global__ __launch_bounds__(kBlock, 4) void single_beam_vocab_kernel(const __grid_constant__ VocabBatch batch) {
  const auto& p = batch.groups[blockIdx.y];
  __shared__ Shared s;
  const int t = threadIdx.x, lane = device::get_lane_id();
  const int first = blockIdx.x * kBlock + t, stride = gridDim.x * kBlock;
  const int width = p.width, target = p.nstop ? 2 * width : width;
  Key* keys = p.scratch;
  Key* winners = keys + width * kNumTiles;
  auto* norms = reinterpret_cast<float2*>(winners + kBins);
  auto* state = reinterpret_cast<uint32_t*>(norms + width);
  Segment grid(state);

  // Two independent histograms allow the second selection to consume the
  // first one's output without another grid barrier for scratch reuse.
  for (int i = first; i < 2 * kStateSize; i += stride)
    state[i] = 0;
  reset_hist(s);
  for (int row = blockIdx.x; row < width; row += gridDim.x) {
    const int input_row = row == 0 ? p.leader : p.tail + (row - 1);
    const auto* stats = p.stats + static_cast<int64_t>(input_row) * kNumTiles;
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
    const int input_row = row == 0 ? p.leader : p.tail + (row - 1);
    const auto* logits = p.logits + static_cast<int64_t>(input_row) * kVocab;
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
      if (p.counts)
        keys[rank] = key;
      else
        write_winner(p, rank, key);
    }
  }
  if (p.counts) {
    grid.sync();
    if (blockIdx.x == 0) route_stops(p, s);
  }
}

template <typename T>
const T* vocab_group_data(const tvm::ffi::Tensor& tensor, int64_t size, host::SymbolicDevice& device) {
  host::TensorMatcher({size}).with_dtype<T>().with_device(device).verify(tensor);
  CHECK_HOST(tensor.byte_offset() % alignof(T) == 0);
  return static_cast<const T*>(host::pointer::offset(tensor.data_ptr(), tensor.byte_offset()));
}

bool select_vocab(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView stats,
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
  constexpr int kFields = 5;
  CHECK_HOST(layout.size() > 0 && layout.size() <= kMaxGroups * kFields && layout.size() % kFields == 0);
  const int32_t groups = static_cast<int32_t>(layout.size() / kFields);
  SymbolicDevice device;
  CHECK_HOST(cum.size() == groups && stops.size() <= groups && mode >= 0 && mode < 27);
  CHECK_HOST(kv_rows.size() == (kv.has_value() ? groups : 0));
  int64_t w = 0;
  for (int32_t g = 0; g < groups; ++g) {
    const int64_t width = layout[g * kFields];
    CHECK_HOST(width > 1 && width <= 256);
    w += width;
  }
  TensorMatcher({-1, kVocab}).with_dtype<bf16_t>().with_device<kDLGPU>(device).verify(logits);
  const int64_t rows = logits.size(0);
  CHECK_HOST(groups <= leaders && leaders < rows && w <= rows && rows <= INT32_MAX);
  TensorMatcher({rows, kNumTiles}).with_dtype<int64_t>().with_device(device).ensure_alignment(8).verify(stats);
  TensorMatcher({w * (kNumTiles + 1) + groups * (kBins + kStateSize)})
      .with_dtype<int64_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(scratch);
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
  int32_t max_width = 0;
  int64_t offset = 0, stop_index = 0;
  for (int32_t g = 0; g < groups; ++g) {
    auto& p = batch.groups[g];
    const int64_t width = layout[g * kFields];
    const int64_t leader = layout[g * kFields + 1];
    const int64_t tail = layout[g * kFields + 2];
    const int64_t len = layout[g * kFields + 3];
    const int64_t kv_start = layout[g * kFields + 4];
    CHECK_HOST(leader >= 0 && leader < leaders && tail >= 0 && tail <= rows - leaders - (width - 1));
    CHECK_HOST(len >= 0 && len <= INT32_MAX);
    p.width = static_cast<int32_t>(width);
    max_width = std::max(max_width, p.width);
    p.leader = static_cast<int32_t>(leader);
    p.tail = static_cast<int32_t>(leaders + tail);
    p.mode = static_cast<int32_t>(mode);
    p.logits = static_cast<const bf16_t*>(logits.data_ptr());
    p.stats = static_cast<const float2*>(stats.data_ptr());
    p.cum = vocab_group_data<float>(cum[g], width, device);
    p.scratch = static_cast<Key*>(scratch.data_ptr()) + offset * (kNumTiles + 1) + g * (kBins + kStateSize);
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
  const int32_t limit = init_once(dev.device_id, [=]() { return capacity(single_beam_vocab_kernel, dev); });
  const int32_t blocks = std::min(limit / groups, std::max(32, max_width));
  if (!blocks) return false;
  LaunchKernel(dim3(blocks, groups), kBlock, dev).enable_cooperative()(single_beam_vocab_kernel, batch);
  return true;
}

}  // namespace sglang::single_beam
