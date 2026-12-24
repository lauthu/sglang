# SPDX-License-Identifier: Apache-2.0
"""Full-vocabulary row reductions for the CuTe beam kernel.

Prefill and decode share the same FP32 reduction. Keep the lane order of
the reference row_logsumexp for normal inputs.
"""

import math

import cutlass
from cutlass import Float32, Int32, Uint32, Uint64, const_expr, cute

from sglang.kernels.ops.gemm.beam.tiles import LM_HEAD_TILE_N
from sglang.kernels.ops.sampling.beam.common import BLOCK, WARPS_PER_CTA
from sglang.kernels.ops.sampling.beam.launch import (
    fma_rn,
    mul_rn,
)
from sglang.kernels.ops.sampling.beam.mega.layout import (
    NATIVE_ITEMS_PER_THREAD,
    NATIVE_STEP,
)
from sglang.kernels.ops.sampling.beam.online_lse import block_reduce
from sglang.kernels.ops.sampling.beam.radix import sortable

_SCALAR_WARPS_PER_TILE = LM_HEAD_TILE_N // 32
TILES_PER_STEP = NATIVE_STEP // LM_HEAD_TILE_N


@cute.jit
def raw_logit_key(z):
    # CUDA topk ranks all NaN signs and payloads first. A scalar load
    # can retain the original negative NaN bits until the integer max.
    return Uint32(cutlass.select_(cute.math.isnan(z), Uint32(0xFFFFFFFF), sortable(z)))


@cute.jit
def _legacy_exp(x: Float32):
    # Match the rounded scale and non-FTZ exponential used by tl.exp.
    return cute.math.exp2(
        mul_rn(x, Float32(1.4426950408889634)), approx=True, ftz=False
    )


@cute.jit
def _merge_step(m, total, mb, s):
    top = cute.arch.fmax(m, mb, nan=True)
    a = _legacy_exp(Float32(cutlass.select_(m == top, Float32(0), m - top)))
    b = _legacy_exp(Float32(cutlass.select_(mb == top, Float32(0), mb - top)))
    block = Float32(
        cutlass.select_(
            (mb == Float32(-math.inf)) | (mb == Float32(math.inf)), Float32(1), s
        )
    )
    return top, fma_rn(total, a, mul_rn(block, b))


@cute.jit
def _finish_norm(m, total):
    # Triton emits a literal NaN for the maximum, with a different payload
    # from the hardware maximum instruction.
    m = Float32(cutlass.select_(cute.math.isnan(total), Float32(math.nan), m))
    return m, cute.math.log(total, fastmath=False)


@cute.jit
def finish_prefill_norm(norms, steps):
    """Preserve the reference's left-to-right FP32 rescaling order."""
    m, total = Float32(-math.inf), Float32(0)
    for i in cutlass.range(0, steps, 1):
        m, total = _merge_step(m, total, norms[2 * i], norms[2 * i + 1])
    m, s = _finish_norm(m, total)
    norms[0] = m
    norms[1] = s


@cute.jit
def native_norm(
    row,
    vocab,
    warp,
    partial,
    maxima,
    vec: cutlass.Constexpr,
    pack: cutlass.Constexpr,
    partial_vector: cutlass.Constexpr,
    step=None,
):
    """Return row (max, log sum), or a single step's (max, sum) for prefill."""
    items = NATIVE_ITEMS_PER_THREAD
    t = cute.arch.thread_idx()[0]
    m = Float32(-math.inf)
    total = Float32(0)
    base = Int32(0) if const_expr(step is None) else step * NATIVE_STEP
    while base < vocab:
        x = cute.make_rmem_tensor(items, row.element_type)
        mine = Float32(-math.inf)
        # Keep the lane elements statically indexed. Using a fully unrolled
        # dynamic loop here also unrolls the loads but slows native decode.
        for i in cutlass.range_constexpr(items // vec):
            col = base + (i * BLOCK + t) * vec
            if col + vec <= vocab:
                if const_expr(vec > 1):
                    # The launcher checks row alignment.
                    src = cute.make_ptr(
                        row.element_type,
                        (row.iterator + col).toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    dst = cute.make_tensor(x.iterator + i * vec, cute.make_layout(vec))
                    cute.autovec_copy(cute.make_tensor(src, cute.make_layout(vec)), dst)
                else:
                    x[i] = row[col]
            else:
                for j in cutlass.range_constexpr(vec):
                    x[i * vec + j] = row.element_type(-math.inf)
                    if const_expr(partial_vector):  # noqa: SIM102
                        if col + j < vocab:
                            x[i * vec + j] = row[col + j]

            # A NaN must survive both the raw tile cutoff and the row LSE,
            # even when another value in its block is infinite.
            part = Float32(-math.inf)
            for j in cutlass.range_constexpr(vec):
                part = cute.arch.fmax(part, Float32(x[i * vec + j]), nan=True)
            mine = cute.arch.fmax(mine, part, nan=True)
            if const_expr(maxima is not None):
                if const_expr(vec == 8):
                    tile_key = sortable(
                        cute.arch.warp_reduction(
                            part,
                            lambda a, b: cute.arch.fmax(a, b, nan=True),
                            threads_in_group=16,
                        )
                    )
                else:
                    key = (
                        raw_logit_key(part) if const_expr(vec == 1) else sortable(part)
                    )
                    tile_key = cute.arch.warp_redux_sync(key, "max")
                if const_expr(vec == 1):
                    if t % 32 == 0:
                        partial[i * WARPS_PER_CTA + t // 32] = tile_key
                else:
                    if (t % (LM_HEAD_TILE_N // vec) == 0) & (col < vocab):
                        maxima[col // LM_HEAD_TILE_N] = Uint64(tile_key) << Uint64(32)

        mb = block_reduce(mine, warp, False)
        if const_expr(vec == 1 and maxima is not None):  # noqa: SIM102
            # In the scalar layout a tile spans four adjacent warps.
            if (t < TILES_PER_STEP) & (base + t * LM_HEAD_TILE_N < vocab):
                key = Uint32(partial[t * _SCALAR_WARPS_PER_TILE])
                for k in cutlass.range_constexpr(1, _SCALAR_WARPS_PER_TILE):
                    key = max(key, Uint32(partial[t * _SCALAR_WARPS_PER_TILE + k]))
                maxima[base // LM_HEAD_TILE_N + t] = Uint64(key) << Uint64(32)

        values = cute.make_rmem_tensor(items, Float32)
        for j in cutlass.range_constexpr(items):
            values[j] = _legacy_exp(Float32(x[j]) - mb)
        # Blackwell reduces FP32x2 values before adding the two components.
        for level in cutlass.range_constexpr(6 if pack == 1 else 5):
            d = pack << level
            for i in cutlass.range_constexpr(0, items, 2 * d):
                for j in cutlass.range_constexpr(pack):
                    values[i + j] = values[i + j] + values[i + j + d]
        subtotal = values[0]
        if const_expr(pack == 2):
            subtotal = subtotal + values[1]
        s = block_reduce(subtotal, warp, True)
        if const_expr(step is None):
            m, total = _merge_step(m, total, mb, s)
            base += items * BLOCK
        else:
            m, total = mb, s
            base = vocab
    if const_expr(step is None):
        m, total = _finish_norm(m, total)
    return m, total
