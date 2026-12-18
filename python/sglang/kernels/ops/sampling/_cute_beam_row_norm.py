# SPDX-License-Identifier: Apache-2.0
"""Full-vocabulary row reductions for the CuTe beam kernel.

Match the installed row_logsumexp, including its per-lane order. Both
prefill and decode use the same reduction calibrated at worker startup.
"""

import math

import cutlass
from cutlass import Float32, Int32, Int64, Uint32, Uint64, const_expr, cute

from sglang.kernels.ops.sampling._cute_beam import (
    fma_rn,
    mul_rn,
    view,
)
from sglang.kernels.ops.sampling._cute_beam_radix import sortable


@cute.jit
def _legacy_exp(x: Float32):
    # Match the rounded scale and non-FTZ exponential used by tl.exp.
    return cute.math.exp2(
        mul_rn(x, Float32(1.4426950408889634)), approx=True, ftz=False
    )


@cute.jit
def _block_reduce(x, warp, add: cutlass.Constexpr):
    t = cute.arch.thread_idx()[0]
    for i in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(x, offset=16 >> i)
        if const_expr(add):
            x = x + other
        else:
            x = cute.arch.fmax(x, other)
    if t % 32 == 0:
        warp[t // 32] = x
    cute.arch.sync_threads()
    x = warp[t % 8]
    for i in cutlass.range_constexpr(3):
        other = cute.arch.shuffle_sync_bfly(x, offset=4 >> i)
        if const_expr(add):
            x = x + other
        else:
            x = cute.arch.fmax(x, other)
    cute.arch.sync_threads()
    return x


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
    items: cutlass.Constexpr = 64,
):
    """Reduce 16K columns, or 8K for a trie chunk. Optionally emit tile maxima."""
    t = cute.arch.thread_idx()[0]
    m = Float32(-math.inf)
    total = Float32(0)
    base = Int32(0)
    while base < vocab:
        x = cute.make_rmem_tensor(items, row.element_type)
        mine = Float32(-math.inf)
        # Keep the lane elements statically indexed. Using a fully unrolled
        # dynamic loop here also unrolls the loads but slows native decode.
        for i in cutlass.range_constexpr(items // vec):
            col = base + (i * 256 + t) * vec
            if col + vec <= vocab:
                if const_expr(vec > 1):
                    # Probe and admission check row alignment.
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

            # fmax ignores individual NaNs, including the first element.
            part = Float32(-math.inf)
            for j in cutlass.range_constexpr(vec):
                part = cute.arch.fmax(part, Float32(x[i * vec + j]))
            mine = cute.arch.fmax(mine, part)
            if const_expr(maxima is not None):
                if const_expr(vec == 8):
                    tile_key = sortable(
                        cute.arch.warp_reduction_max(part, threads_in_group=16)
                    )
                else:
                    tile_key = cute.arch.warp_redux_sync(sortable(part), "max")
                if const_expr(vec == 1):
                    if t % 32 == 0:
                        partial[i * 8 + t // 32] = tile_key
                else:
                    if (t % (128 // vec) == 0) & (col < vocab):
                        maxima[col // 128] = Uint64(tile_key) << Uint64(32)

        mb = _block_reduce(mine, warp, False)
        if const_expr(vec == 1 and maxima is not None):  # noqa: SIM102
            # In the scalar layout a tile spans four adjacent warps.
            if (t < items * 2) & (base + t * 128 < vocab):
                key = Uint32(partial[t * 4])
                for k in cutlass.range_constexpr(1, 4):
                    key = max(key, Uint32(partial[t * 4 + k]))
                maxima[base // 128 + t] = Uint64(key) << Uint64(32)

        values = cute.make_rmem_tensor(items, Float32)
        for j in cutlass.range_constexpr(items):
            values[j] = _legacy_exp(Float32(x[j]) - mb)
        # Blackwell reduces FP32x2 values before adding the two components.
        levels = 6 if const_expr(items == 64) else 5
        for level in cutlass.range_constexpr(levels if pack == 1 else levels - 1):
            d = pack << level
            for i in cutlass.range_constexpr(0, items, 2 * d):
                for j in cutlass.range_constexpr(pack):
                    values[i + j] = values[i + j] + values[i + j + d]
        subtotal = values[0]
        if const_expr(pack == 2):
            subtotal = subtotal + values[1]
        s = _block_reduce(subtotal, warp, True)
        top = cute.arch.fmax(m, mb)
        a = _legacy_exp(Float32(cutlass.select_(m == top, Float32(0), m - top)))
        b = _legacy_exp(Float32(cutlass.select_(mb == top, Float32(0), mb - top)))
        block = Float32(
            cutlass.select_(
                (mb == Float32(-math.inf)) | (mb == Float32(math.inf)), Float32(1), s
            )
        )
        total = fma_rn(total, a, mul_rn(block, b))
        m = top
        base += items * 256
    return m, cute.math.log(total, fastmath=False)


class VocabNormProbe:
    """Use the same specialization as selection, on calibration rows only."""

    def __init__(self, dtype, vec: int, pack: int, partial_vector: bool):
        self.dtype = dtype
        self.vec = vec
        self.pack = pack
        self.partial_vector = partial_vector

    @cute.kernel
    def native(self, params: tuple):
        row = cute.arch.block_idx()[0]
        vocab = Int32(params[2])
        logits = view(
            params[0] + Int64(row) * params[3] * (self.dtype.width // 8), self.dtype
        )
        out = view(params[1], Float32)
        smem = cutlass.memory.SmemAllocator()
        warp = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
        m, s = native_norm(
            logits, vocab, warp, None, None, self.vec, self.pack, self.partial_vector
        )
        if cute.arch.thread_idx()[0] == 0:
            out[row * 2] = m
            out[row * 2 + 1] = s
