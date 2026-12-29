// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include "radix.cuh"
#include <math_constants.h>

namespace sglang::beam {

// All spans in this header are contiguous, disjoint and required. Indices
// count elements of the pointed-to type. Shared arrays belong to one CTA.

SGL_DEVICE uint32_t raw_logit_key(float z) {
  // Top-k ranks all NaN signs and payloads above infinity.
  return isnan(z) ? ~0u : sortable(z);
}

SGL_DEVICE float native_exp(float x) {
  // Match tl.exp's rounded scale and non-FTZ exponential.
  return device::beam::ptx::ex2(__fmul_rn(x, device::math::log2e));
}

SGL_DEVICE float2 merge_step(float2 acc, float2 step) {
  const float m = max_nan(acc.x, step.x);
  const float a = native_exp(acc.x == m ? 0.f : __fsub_rn(acc.x, m));
  const float b = native_exp(step.x == m ? 0.f : __fsub_rn(step.x, m));
  const float sum = isinf(step.x) ? 1.f : step.y;
  return {m, __fmaf_rn(acc.y, a, __fmul_rn(sum, b))};
}

SGL_DEVICE float2 finish_norm(float2 acc) {
  // Triton's literal NaN differs from the maximum instruction's payload.
  return {isnan(acc.y) ? __uint_as_float(0x7fc00000u) : acc.x, logf(acc.y)};
}

// Global norms[tasks] holds this request's float2 pairs in step order.
// One thread overwrites slot zero with the normalizer used after ranking.
SGL_DEVICE void finish_prefill_norm(float2* norms, int32_t tasks) {
  // Steps run in parallel but the reference rescales them left to right.
  float2 acc = {-CUDART_INF_F, 0.f};
  for (int32_t i = 0; i < tasks; ++i) {
    acc = merge_step(acc, norms[i]);
  }
  norms[0] = finish_norm(acc);
}

// A full CTA reduces one step starting at column base to (peak, shifted sum).
// The same loads produce a maximum in the high 32 bits of each tile key.
// row[vocab] is a read-only global row without pitch padding. The global
// maxima[ceil(vocab / VOCAB_TILE)] view aliases that row's candidate keys.
// Shared warp[WARPS_PER_CTA] holds reduction partials. Scalar loads combine
// tile keys through shared partial[NATIVE_ITEMS, WARPS_PER_CTA] in row-major
// order. Vector loads leave the one-element placeholder unused.
template <typename T, int Vec, bool Partial>
SGL_DEVICE float2
native_step(const T* __restrict__ row, int32_t vocab, int32_t base, float* warp, uint32_t* partial, uint64_t* maxima) {
  static_assert(THREADS_PER_CTA == 256 && NATIVE_ITEMS == 64 && VOCAB_TILE == 128);
  static_assert(Vec == 1 || Vec * sizeof(T) == 16);
  constexpr int chunks = NATIVE_ITEMS / Vec;
  const int32_t t = threadIdx.x;
  device::AlignedVector<T, Vec> x[chunks];  // Thread-local [chunks, Vec] logits for this step.
  float mine = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < chunks; ++i) {
    const int32_t col = base + (i * THREADS_PER_CTA + t) * Vec;
    if (col + (Partial ? Vec - 1 : 0) < vocab) {
      x[i].load(row + col);
    } else {
      // A pitched row can end exactly at the last logical token.
#pragma unroll
      for (int j = 0; j < Vec; ++j) {
        x[i][j] = Partial && col + j < vocab ? row[col + j] : device::cast<T>(-CUDART_INF_F);
      }
    }
  }

#pragma unroll
  for (int i = 0; i < chunks; ++i) {
    const int32_t col = base + (i * THREADS_PER_CTA + t) * Vec;
    float part = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < Vec; ++j) {
      part = max_nan(part, device::cast<float>(x[i][j]));
    }
    mine = max_nan(mine, part);
    if constexpr (Vec == 1) {
      const auto key = device::warp::reduce_max(raw_logit_key(part));
      if (t % 32 == 0) {
        partial[i * WARPS_PER_CTA + t / 32] = key;
      }
    } else {
      constexpr int lanes = VOCAB_TILE / Vec;
      const auto key = device::warp::reduce_max<lanes>(sortable(part));
      if (t % lanes == 0 && col < vocab) {
        maxima[col / VOCAB_TILE] = uint64_t{key} << 32;
      }
    }
  }

  const float peak = block_reduce<false>(mine, warp);
  if constexpr (Vec == 1) {
    // The block reduction publishes all four warp partials of each tile.
    if (t < TILES_PER_STEP && base + t * VOCAB_TILE < vocab) {
      constexpr int warps = VOCAB_TILE / 32;
      auto key = partial[t * warps];
#pragma unroll
      for (int j = 1; j < warps; ++j) {
        key = max(key, partial[t * warps + j]);
      }
      maxima[base / VOCAB_TILE + t] = uint64_t{key} << 32;
    }
  }

  // Match the lane-local reduction tree of the native row_logsumexp.
  // Blackwell adds FP32 pairs before combining their two components.
  float values[NATIVE_ITEMS];  // Thread-local shifted exponentials in load order.
#pragma unroll
  for (int i = 0; i < NATIVE_ITEMS; ++i) {
    values[i] = native_exp(__fsub_rn(device::cast<float>(x[i / Vec][i % Vec]), peak));
  }
  constexpr int pack_size = SGL_CUDA_ARCH >= 1000 ? 2 : 1;
#pragma unroll
  for (int d = pack_size; d < NATIVE_ITEMS; d *= 2) {
#pragma unroll
    for (int i = 0; i < NATIVE_ITEMS; i += 2 * d) {
#pragma unroll
      for (int j = 0; j < pack_size; ++j) {
        values[i + j] = __fadd_rn(values[i + j], values[i + j + d]);
      }
    }
  }
  const float subtotal = pack_size == 2 ? __fadd_rn(values[0], values[1]) : values[0];
  return {peak, block_reduce<true>(subtotal, warp)};
}

// Prefill splits one row across CTAs and merges step pairs after grid sync.
// Decode assigns a full parent row to one CTA and returns (peak, log mass).
// Pass global row[vocab] and maxima[ceil(vocab / VOCAB_TILE)] through to
// native_step. Reuse shared warp[WARPS_PER_CTA] and scalar-load scratch
// partial[NATIVE_ITEMS, WARPS_PER_CTA] (one unused element for Vec > 1)
// after each step's final block reduction.
template <typename T, bool First, int Vec, bool Partial>
SGL_DEVICE float2
native_norm(const T* row, int32_t vocab, int32_t task, float* warp, uint32_t* partial, uint64_t* maxima) {
  if constexpr (First) {
    return native_step<T, Vec, Partial>(row, vocab, task * NATIVE_STEP, warp, partial, maxima);
  } else {
    float2 acc = {-CUDART_INF_F, 0.f};
    for (int32_t base = 0; base < vocab; base += NATIVE_STEP) {
      acc = merge_step(acc, native_step<T, Vec, Partial>(row, vocab, base, warp, partial, maxima));
    }
    return finish_norm(acc);
  }
}

}  // namespace sglang::beam
