// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "single_beam_prefill.cuh"
#include "single_beam_trie.cuh"

namespace sglang::single_beam {

struct RootGroup {
  const float* cum;
  int32_t leader, width, offset;
};

struct RootParams {
  const float* logits;
  const int32_t* children;
  const uint8_t* mask;
  int64_t* tokens;
  int64_t* parents;
  float* scores;
  int64_t* prefix;
  float* partial;
  Key* winners;
  Key* keys;
  uint32_t* state;
  int32_t columns, c, valid, token_start;
  RootGroup groups[kMaxGroups];
};

SGL_DEVICE void write_root(const RootParams& p, int32_t dst, int32_t code, float score) {
  p.tokens[dst] = p.token_start + code;
  p.parents[dst] = 0;
  p.scores[dst] = score;
  if (p.prefix) p.prefix[dst] = code;
}

// D0 expands one parent, so the unnormalized logits determine the order.
// Subtract the full-vocabulary normalizer only after breaking ties by code.
__global__ __launch_bounds__(kBlock, 4) void single_trie_prefill_kernel(const __grid_constant__ RootParams p) {
  static_assert(kBlock == kReductionThreads);
  const int32_t group = blockIdx.y;
  const RootGroup g = p.groups[group];
  const int32_t t = threadIdx.x, first = blockIdx.x * kBlock + t, stride = gridDim.x * kBlock;
  const int32_t target = min(g.width, p.c);
  // The immutable index lists all live codes followed by masked codes in
  // physical order. Include exactly enough masked slots to fill the beam.
  const int32_t n = max(target, p.valid);
  const float* row = p.logits + g.leader * p.columns;
  const float* logits = row + p.token_start;
  const uint32_t neg = sortable(-CUDART_INF_F);
  Key* winners = p.winners + group * kBins;
  Key* keys = p.keys + group * p.c;
  uint32_t* state = p.state + group * kStateSize;
  Segment grid(state);
  __shared__ Shared s;

  if (n > kBins) {
    for (int i = first; i < kStateSize; i += stride)
      state[i] = 0;
    reset_hist(s);
  } else if (!first) {
    // Small roots still use the segment barrier for the reduction.
    state[kStateSize - 1] = 0;
  }
  for (int32_t i = first; i < n; i += stride) {
    const int32_t code = p.children[i];
    const uint32_t key = i < p.valid ? sortable(logits[code]) : neg;
    const Key packed = (Key(key) << 32) | ~static_cast<uint32_t>(code);
    if (n <= kBins) {
      winners[i] = packed;
    } else {
      keys[i] = packed;
      atomicAdd(s.hist + (key >> 21), 1u);
    }
  }
  // Reuse the initial grid barrier and the first radix barrier to
  // publish the vocabulary maximum and each partial sum, respectively.
  float* maxima = p.partial + 2 * group * kBlock;
  float* sums = maxima + kBlock;
  float m = -CUDART_INF_F;
  for (int i = first; i < p.columns; i += stride)
    m = prefill_max(m, row[i]);
  m = prefill_block_max(m, s.warp);
  if (!t) {
    maxima[blockIdx.x] = m;
    s.offset = -1;
  }
  grid.sync();

  m = prefill_block_max(t < gridDim.x ? maxima[t] : -CUDART_INF_F, s.warp);
  const float shift = isinf(m) ? 0.f : m;
  const int blocks = prefill_blocks(p.columns);
  if (blockIdx.x < blocks) {
    const float sum = prefill_partial_sum(row, p.columns, shift);
    if (!t) sums[blockIdx.x] = sum;
  }
  uint32_t kept = n;
  if (n > kBins) {
    publish(s, state + 2);
    kept = select_topk<1>(grid, keys, winners, state, n, target, s);
  } else {
    grid.sync();
  }
  __shared__ float scratch[kBlock];
  const float total = prefill_sum(t < blocks ? sums[t] : 0.f, scratch);
  if (!t) s.warp[0].x = logf(total) + shift;
  __syncthreads();
  const float lse = s.warp[0].x;
  Key mine;
  const int32_t rank = kept <= 256 ? rank_trie_winner<256>(winners, kept, target, s, mine)
                                   : rank_trie_winner(winners, kept, target, s, mine);
  if (rank >= 0) {
    const uint32_t key = mine >> 32;
    const int32_t slot = static_cast<int32_t>(~static_cast<uint32_t>(mine));
    const float prior = g.cum[0];
    const float score =
        prior == -CUDART_INF_F || key == neg ? -CUDART_INF_F : __fadd_rn(prior, __fsub_rn(decode(key), lse));
    // The root mask distinguishes a model-masked legal child of a dead
    // parent from a masked padding slot. Preserve the former's code.
    const int32_t code = key == neg && (prior != -CUDART_INF_F || !p.mask[slot]) ? p.children[0] : slot;
    write_root(p, g.offset + rank, code, score);
    if (rank == 0) s.offset = code;
  }
  if (target < g.width) {
    __syncthreads();
    // Only the block containing rank 0 pads the beam, avoiding a grid barrier.
    if (s.offset >= 0) {
      for (int32_t i = target + t; i < g.width; i += kBlock)
        write_root(p, g.offset + i, s.offset, -CUDART_INF_F);
    }
  }
}

bool launch_trie_prefill(
    View logits,
    const PerGroup cum,
    View children,
    View mask,
    View tokens,
    View parents,
    View scores,
    OptView prefix,
    View scratch,
    int32_t valid,
    const tvm::ffi::Array<int64_t> layout,
    int32_t token_start) {
  using namespace host;
  SymbolicDevice device;
  SymbolicSize rows{"rows"}, columns{"columns"}, width{"width"}, codebook{"codebook"};
  TensorMatcher({rows, columns}).with_dtype<float>().with_device<kDLGPU>(device).verify(logits);
  TensorMatcher({codebook}).with_dtype<int32_t>().with_device(device).verify(children);
  TensorMatcher({1, codebook}).with_dtype<uint8_t>().with_device(device).verify(mask);
  TensorMatcher({width}).with_dtype<float>().with_device(device).verify(scores);
  TensorMatcher({width}).with_dtype<int64_t>().with_device(device).verify(tokens).verify(parents);
  const auto n = rows.unwrap(), cols = columns.unwrap(), c = codebook.unwrap();
  CHECK_HOST(1 < c && c <= 16384 && n > 0 && cols > c && n <= INT32_MAX / cols);
  CHECK_HOST(token_start >= 0 && token_start <= INT32_MAX - c && token_start + c <= cols);
  CHECK_HOST(0 <= valid && valid <= c && cols >= 2048 && cols <= (1 << 21));
  CHECK_HOST(cum.size() > 0 && cum.size() <= kMaxGroups && layout.size() == 2 * cum.size());
  const auto groups = static_cast<int32_t>(cum.size());
  RootParams p{};
  int32_t offset = 0;
  for (int32_t i = 0; i < groups; ++i) {
    const int64_t count = layout[2 * i], leader = layout[2 * i + 1];
    CHECK_HOST(1 < count && count <= kBins && 0 <= leader && leader < n);
    const auto prior = cum[i];
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(prior);
    CHECK_HOST(prior.byte_offset() % alignof(float) == 0);
    const auto* value = static_cast<const float*>(pointer::offset(prior.data_ptr(), prior.byte_offset()));
    p.groups[i] = {value, static_cast<int32_t>(leader), static_cast<int32_t>(count), offset};
    offset += static_cast<int32_t>(count);
  }
  CHECK_HOST(offset == width.unwrap());
  if (prefix.has_value()) {
    TensorMatcher({width, 1}).with_dtype<int64_t>().with_device(device).verify(prefix.value());
    p.prefix = static_cast<int64_t*>(prefix.value().data_ptr());
  }
  TensorMatcher({groups * (kStateSize / 2 + kBins + c + kBlock)})
      .with_dtype<int64_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(scratch);
  p.state = static_cast<uint32_t*>(scratch.data_ptr());
  p.winners = reinterpret_cast<Key*>(p.state + groups * kStateSize);
  p.keys = p.winners + groups * kBins;
  p.partial = reinterpret_cast<float*>(p.keys + groups * c);
  p.logits = static_cast<const float*>(logits.data_ptr());
  p.children = static_cast<const int32_t*>(children.data_ptr());
  p.mask = static_cast<const uint8_t*>(mask.data_ptr());
  p.tokens = static_cast<int64_t*>(tokens.data_ptr());
  p.parents = static_cast<int64_t*>(parents.data_ptr());
  p.scores = static_cast<float*>(scores.data_ptr());
  p.columns = static_cast<int32_t>(cols);
  p.c = static_cast<int32_t>(c);
  p.valid = valid;
  p.token_start = token_start;

  constexpr auto kernel = single_trie_prefill_kernel;
  const auto dev = device.unwrap();
  const int32_t blocks = init_once(dev.device_id, [=]() { return capacity(kernel, dev); });
  int32_t per_group = (std::min(p.c, kBins) + 31) / 32;
  per_group = std::max(per_group, (p.columns + 8191) / 8192);
  if (per_group * groups > blocks) return false;
  LaunchKernel(dim3(per_group, groups), kBlock, dev).enable_cooperative()(kernel, p);
  return true;
}

}  // namespace sglang::single_beam
