# SPDX-License-Identifier: Apache-2.0
"""Reproduce compact trie head normalization within a cooperative launch."""

import math

import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, cute

from sglang.kernels.ops.sampling._cute_beam import add_rn, sub_rn, view
from sglang.kernels.ops.sampling._cute_beam_row_norm import native_norm


@cute.jit
def chunk_norm(row, vocab, warp, pack: cutlass.Constexpr):
    """One aligned BF16 vocabulary chunk from an 8K-column projection."""
    return native_norm(row, vocab, warp, None, None, 8, pack, False, 32)


@cute.jit
def merge_norm(mx, lse, my, lsy):
    """Fold a chunk in vocabulary order, matching torch.logaddexp in FP32.

    Round both intermediate sums before subtracting the new maximum. Even
    when the old maximum wins, cancelling it algebraically changes the result.
    """
    top = cute.arch.fmax(mx, my)
    a = sub_rn(add_rn(lse, mx), top)
    b = sub_rn(add_rn(lsy, my), top)
    hi = cute.arch.fmax(a, b)
    gap = -cute.math.abs(sub_rn(a, b))
    extra = cute.math.log1p(cute.math.exp(gap, fastmath=False), fastmath=False)
    total = add_rn(hi, extra)
    same_inf = (a == b) & (cute.math.abs(a) == Float32(math.inf))
    return top, Float32(cutlass.select_(same_inf, a, total))


class TrieNormProbe:
    """Run both reductions on scratch operands once, before serving."""

    def __init__(self, pack: int):
        self.pack = pack

    @cute.kernel
    def check(self, params: tuple):
        r = cute.arch.block_idx()[0]
        t = cute.arch.thread_idx()[0]
        size = Int32(params[2])
        row = view(params[0] + Int64(r) * Int64(size) * 2, BFloat16)
        norm = view(params[1], Float32)
        smem = cutlass.memory.SmemAllocator()
        warp = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
        m, s = chunk_norm(row, size, warp, self.pack)
        if t == 0:
            norm[2 * r] = m
            norm[2 * r + 1] = s

        # Check the logaddexp independently. Otherwise an early rounding
        # difference can be lost when the next projection chunk dominates.
        pairs = view(params[3], Float32)
        out = view(params[4], Float32)
        i = r * 256 + t
        mx, lse = merge_norm(
            pairs[4 * i], pairs[4 * i + 1], pairs[4 * i + 2], pairs[4 * i + 3]
        )
        out[2 * i] = mx
        out[2 * i + 1] = lse
