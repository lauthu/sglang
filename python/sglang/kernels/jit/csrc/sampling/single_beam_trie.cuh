// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/once.h>

#include "single_beam.cuh"
#include "single_beam_radix.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang::single_beam {

struct TrieParams {
  const float* __restrict__ logits;
  const float2* __restrict__ stats;
  const int64_t* __restrict__ prefix;
  const float* __restrict__ cum;
  const int32_t* __restrict__ ptr;
  const int32_t* __restrict__ children;
  const int32_t* __restrict__ slots;
  const int2* __restrict__ rank;
  const uint8_t* __restrict__ mask;
  const int64_t* __restrict__ kv_rows;
  int32_t* table;
  int64_t* tokens;
  int64_t* parents;
  float* scores;
  int64_t* out_prefix;
  int32_t* old_kv;
  int32_t* new_kv;
  Key* keys;
  Key* winners;
  uint32_t* state;
  int32_t* codes;
  int64_t pitch;
  int32_t width, c, row_stride, kv_start, token_start, mode;
};

template <bool kFinal, bool kSparse>
SGL_DEVICE int32_t parent_index(const TrieParams& p, int32_t row) {
  if constexpr (!kFinal) return static_cast<int32_t>(p.prefix[row]);
  const auto ab = static_cast<int32_t>(p.prefix[2 * row] * p.c + p.prefix[2 * row + 1]);
  if constexpr (!kSparse) return ab;
  // Rank among sorted, unique AB keys. Row 0 is reserved for absent AB.
  const int2 entry = p.rank[ab >> 5];
  const uint32_t bit = 1u << (ab & 31);
  return (entry.y & bit) ? entry.x + __popc(entry.y & (bit - 1)) + 1 : 0;
}

// Invert the rank in the complement of the valid slots. The number of
// invalid slots preceding valid slot i is slots[i] - i, a monotone array.
SGL_DEVICE int32_t padding_slot(const int32_t* slots, int32_t degree, int32_t j) {
  int32_t lo = 0, hi = degree;
  while (lo < hi) {
    const int32_t mid = (lo + hi) / 2;
    if (slots[mid] - mid <= j)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo + j;
}

template <bool kFinal, bool kSparse>
__global__ __launch_bounds__(kBlock, 4) void single_trie_kernel(TrieParams p) {
  static_assert(!kSparse || kFinal);
  static_assert(kBlock == kReductionThreads);
  auto grid = cooperative_groups::this_grid();
  __shared__ Shared s;
  const int32_t t = threadIdx.x, first = blockIdx.x * kBlock + t, stride = gridDim.x * kBlock;
  const int32_t w = p.width, c = p.c;
  const int32_t lower = min(w, min(c, p.row_stride));
  const uint32_t neg = sortable(-CUDART_INF_F);
  // Private per-call storage. Initialize inside this launch so capture and
  // replay need neither a memset node nor mutable state shared by streams.
  for (int i = first; i < kStateSize; i += stride)
    p.state[i] = 0;
  reset_hist(s);
  grid.sync();
  for (int32_t row = blockIdx.x; row < w; row += gridDim.x) {
    const int32_t parent = parent_index<kFinal, kSparse>(p, row);
    const int32_t start = p.ptr[parent], degree = p.ptr[parent + 1] - start;
    // After ceil(width / lower) rows at least width keys beat all further
    // padding on (score, -flat). Keep every valid child, even on dead beams.
    const int32_t count = row * lower < w ? max(degree, lower) : degree;
    const float prior = p.cum[row];
    if (!t) {
      s.offset = atomicAdd(p.state, static_cast<uint32_t>(count));
      if constexpr (!kFinal) p.old_kv[row] = p.table[p.kv_rows[row] * p.pitch + p.kv_start];
    }
    const float2 norm = reduce_row(p.stats + row * kNumTiles, s.warp, p.mode);
    const int32_t base = s.offset;
    for (int32_t i = t; i < count; i += kBlock) {
      uint32_t key = neg;
      int32_t slot;
      int32_t code = 0;
      if (i < degree) {
        code = p.children[start + i];
        slot = kSparse ? p.slots[start + i] : code;
        const float z = p.logits[row * c + code];
        const float score =
            prior == -CUDART_INF_F ? -CUDART_INF_F : __fadd_rn(prior, __fsub_rn(__fsub_rn(z, norm.x), norm.y));
        key = sortable(score);
        if constexpr (kSparse) {
          if (z == -CUDART_INF_F) code = p.children[start];
        }
      } else {
        const auto* slots = kSparse ? p.slots : p.children;
        slot = padding_slot(slots + start, degree, i - degree);
        if constexpr (kSparse) code = degree ? p.children[start] : 0;
      }
      const int32_t flat = row * p.row_stride + slot;
      if constexpr (kSparse) p.codes[flat] = code;
      p.keys[base + i] = (Key(key) << 32) | ~static_cast<uint32_t>(flat);
      atomicAdd(s.hist + (key >> 21), 1u);
    }
    __syncthreads();
  }
  publish(s, p.state + 2);
  const uint32_t kept = select_topk(grid, p.keys, p.winners, p.state, -1, w, s);

  // One block ranks 32 packed keys, with eight lanes per key. Only ranks
  // strictly below width commit an output and a KV slot.
  if (32 * blockIdx.x >= kept) return;
  for (int i = t; i < kBins; i += kBlock)
    s.order[i] = i < kept ? p.winners[i] : 0;
  __syncthreads();
  const int32_t item = blockIdx.x * 32 + t / 8;
  const Key mine = s.order[item];
  int32_t rank = 0;
#pragma unroll 4
  for (int j = t % 8; j < kBins; j += 8)
    rank += s.order[j] > mine;
#pragma unroll
  for (int d = 1; d < 8; d *= 2)
    rank += __shfl_xor_sync(0xffffffffu, rank, d);
  if (t % 8 || item >= kept || rank >= w) return;
  const uint32_t key = mine >> 32;
  const int32_t flat = static_cast<int32_t>(~static_cast<uint32_t>(mine));
  const int32_t row = flat / p.row_stride;
  int32_t code = flat % p.row_stride;
  if constexpr (kSparse) {
    code = p.codes[flat];
  } else {
    if (key == neg) {
      const int32_t a = parent_index<kFinal, false>(p, row);
      if (p.cum[row] != -CUDART_INF_F || !p.mask[a * c + code]) {
        const int32_t from = p.ptr[a];
        code = from < p.ptr[a + 1] ? p.children[from] : 0;
      }
    }
  }
  p.tokens[rank] = p.token_start + code;
  p.parents[rank] = row;
  p.scores[rank] = decode(key);
  if constexpr (!kFinal) {
    p.out_prefix[2 * rank] = p.prefix[row];
    p.out_prefix[2 * rank + 1] = code;
    const int32_t kv = p.old_kv[row];
    p.new_kv[rank] = kv;
    p.table[p.kv_rows[rank] * p.pitch + p.kv_start] = kv;
  }
}

using View = tvm::ffi::TensorView;
using OptView = tvm::ffi::Optional<View>;

template <bool kFinal, bool kSparse>
bool launch_trie(
    View logits,
    View stats,
    View prefix,
    View cum,
    View ptr,
    View children,
    OptView slots,
    OptView index,
    OptView mask,
    OptView table,
    OptView kv_rows,
    View tokens,
    View parents,
    View scores,
    OptView out_prefix,
    OptView old_kv,
    OptView new_kv,
    View scratch,
    int32_t row_stride,
    int32_t kv_start,
    int32_t token_start,
    int32_t mode) {
  using namespace host;
  SymbolicDevice device;
  SymbolicSize width{"width"}, codebook{"codebook"}, entries{"entries"};
  TensorMatcher({width, codebook}).with_dtype<float>().with_device<kDLGPU>(device).verify(logits);
  const auto w = width.unwrap(), c = codebook.unwrap();
  CHECK_HOST(w > 0 && w <= kBins && c > 0 && c <= 8192);
  CHECK_HOST(0 <= mode && mode < 27 && token_start >= 0 && token_start <= INT32_MAX - c);
  CHECK_HOST(row_stride > 0 && row_stride <= 16384);
  TensorMatcher({width, kNumTiles}).with_dtype<int64_t>().with_device(device).ensure_alignment(8).verify(stats);
  TensorMatcher({width, kFinal ? 2 : 1}).with_dtype<int64_t>().with_device(device).verify(prefix);
  TensorMatcher({width}).with_dtype<float>().with_device(device).verify(cum).verify(scores);
  TensorMatcher({width}).with_dtype<int64_t>().with_device(device).verify(tokens).verify(parents);
  TensorMatcher({entries}).with_dtype<int32_t>().with_device(device).verify(children);
  TrieParams p{};
  if constexpr (kSparse) {
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(ptr);
    CHECK_HOST(ptr.size(0) >= 2);
    TensorMatcher({entries}).with_dtype<int32_t>().with_device(device).verify(slots.value());
    TensorMatcher({(c * c + 31) / 32, 2})
        .with_dtype<int32_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(index.value());
    p.slots = static_cast<const int32_t*>(slots.value().data_ptr());
    p.rank = static_cast<const int2*>(index.value().data_ptr());
  } else {
    const int64_t rows = kFinal ? c * c : c;
    CHECK_HOST(row_stride == c);
    TensorMatcher({rows + 1}).with_dtype<int32_t>().with_device(device).verify(ptr);
    TensorMatcher({rows, c}).with_dtype<uint8_t>().with_device(device).verify(mask.value());
    p.mask = static_cast<const uint8_t*>(mask.value().data_ptr());
  }
  if constexpr (!kFinal) {
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(table.value());
    TensorMatcher({width}).with_dtype<int64_t>().with_device(device).verify(kv_rows.value());
    TensorMatcher({width, 2}).with_dtype<int64_t>().with_device(device).verify(out_prefix.value());
    TensorMatcher({width, 1}).with_dtype<int32_t>().with_device(device).verify(old_kv.value()).verify(new_kv.value());
    p.pitch = table.value().size(1);
    CHECK_HOST(table.value().size(0) >= w && kv_start >= 0 && kv_start < p.pitch);
    p.table = static_cast<int32_t*>(table.value().data_ptr());
    p.kv_rows = static_cast<const int64_t*>(kv_rows.value().data_ptr());
    p.out_prefix = static_cast<int64_t*>(out_prefix.value().data_ptr());
    p.old_kv = static_cast<int32_t*>(old_kv.value().data_ptr());
    p.new_kv = static_cast<int32_t*>(new_kv.value().data_ptr());
  }
  const int64_t capacity_words = w * row_stride;
  constexpr int64_t overhead = kStateSize / 2 + kBins;
  TensorMatcher({overhead + capacity_words + (kSparse ? capacity_words / 2 : 0)})
      .with_dtype<int64_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(scratch);
  p.logits = static_cast<const float*>(logits.data_ptr());
  p.stats = static_cast<const float2*>(stats.data_ptr());
  p.prefix = static_cast<const int64_t*>(prefix.data_ptr());
  p.cum = static_cast<const float*>(cum.data_ptr());
  p.ptr = static_cast<const int32_t*>(ptr.data_ptr());
  p.children = static_cast<const int32_t*>(children.data_ptr());
  p.tokens = static_cast<int64_t*>(tokens.data_ptr());
  p.parents = static_cast<int64_t*>(parents.data_ptr());
  p.scores = static_cast<float*>(scores.data_ptr());
  p.state = static_cast<uint32_t*>(scratch.data_ptr());
  p.winners = reinterpret_cast<Key*>(p.state + kStateSize);
  p.keys = p.winners + kBins;
  p.codes = reinterpret_cast<int32_t*>(p.keys + capacity_words);
  p.width = static_cast<int32_t>(w);
  p.c = static_cast<int32_t>(c);
  p.row_stride = row_stride;
  p.kv_start = kv_start;
  p.token_start = token_start;
  p.mode = mode;

  constexpr auto kernel = single_trie_kernel<kFinal, kSparse>;
  const auto dev = device.unwrap();
  const auto blocks = init_once(dev.device_id, [=]() {
    return std::min(capacity(kernel, dev), static_cast<int32_t>(4 * runtime::get_sm_count(dev.device_id)));
  });
  if (blocks < kBins / 32) return false;
  LaunchKernel(blocks, kBlock, dev).enable_cooperative()(kernel, p);
  return true;
}

}  // namespace sglang::single_beam
