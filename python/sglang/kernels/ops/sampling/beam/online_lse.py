# SPDX-License-Identifier: Apache-2.0
"""FP32 reduction helpers for beam projection and selection."""

import math

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64, const_expr

from sglang.kernels.ops.sampling.beam.common import (
    BLOCK,
    WARPS_PER_CTA,
)
from sglang.kernels.ops.sampling.beam.launch import (
    _rn,
    fma_rn,
    mul_rn,
    sub_rn,
)


@cute.jit
def block_reduce(x, warp, add: cutlass.Constexpr):
    t = cute.arch.thread_idx()[0]
    for i in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(x, offset=16 >> i)
        if const_expr(add):
            x = x + other
        else:
            x = cute.arch.fmax(x, other, nan=True)
    if t % 32 == 0:
        warp[t // 32] = x
    cute.arch.sync_threads()
    x = warp[t % WARPS_PER_CTA]
    for i in cutlass.range_constexpr(3):
        other = cute.arch.shuffle_sync_bfly(x, offset=4 >> i)
        if const_expr(add):
            x = x + other
        else:
            x = cute.arch.fmax(x, other, nan=True)
    cute.arch.sync_threads()
    return x


@cute.jit
def exp_fast(x):
    return _rn("ex2.approx.ftz.f32", mul_rn(x, Float32(1.4426950408889634)))


@cute.jit
def log_fast(x):
    return mul_rn(_rn("lg2.approx.ftz.f32", x), Float32(0.6931471805599453))


@cute.jit
def merge_pair(mx, sx, my, sy):
    m = cute.arch.fmax(mx, my)
    scale = Float32(0.0) if m == Float32(-math.inf) else m
    a = exp_fast(sub_rn(mx, scale))
    b = exp_fast(sub_rn(my, scale))
    # Match the standalone merge at every level. Round the incoming product
    # first, then fuse the running accumulator with that rounded value.
    return m, fma_rn(sx, a, mul_rn(sy, b))


@cute.jit
def butterfly(m, s, levels: cutlass.Constexpr):
    for k in cutlass.range_constexpr(levels):
        mx = cute.arch.shuffle_sync_bfly(m, offset=1 << k)
        sx = cute.arch.shuffle_sync_bfly(s, offset=1 << k)
        m, s = merge_pair(m, s, mx, sx)
    return m, s


@cute.jit
def reduce_row(stats, offset, warp, tiles, packed=None):
    """Reduce interleaved (max, shifted sum) pairs. The offset counts pairs."""
    t = cute.arch.thread_idx()[0]
    m = Float32(-math.inf)
    s = Float32(0.0)
    i = t
    while i < tiles:
        pair = Int64(offset) + Int64(i)
        if cutlass.const_expr(stats.element_type == Int64):
            # D0 can import the selector without the optional K1 epilogue.
            from quack.utils import i64_to_f32x2

            mx, sx = i64_to_f32x2(stats[pair])
        else:
            j = pair * Int64(2)
            mx, sx = stats[j], stats[j + 1]
        if cutlass.const_expr(packed is not None):
            packed[2 + i] = mx
        m, s = merge_pair(m, s, mx, sx)
        i += BLOCK
    m, s = butterfly(m, s, 5)
    if t % 32 == 0:
        warp[(t // 32) * 2] = m
        warp[(t // 32) * 2 + 1] = s
    cute.arch.sync_threads()
    if t < 32:
        m = Float32(-math.inf)
        s = Float32(0.0)
        if t < WARPS_PER_CTA:
            m = warp[2 * t]
            s = warp[2 * t + 1]
        m, s = butterfly(m, s, 3)
        if t == 0:
            warp[0] = m
            warp[1] = Float32(0.0) if m == Float32(-math.inf) else log_fast(s)
    cute.arch.sync_threads()
    m = warp[0]
    s = warp[1]
    cute.arch.sync_threads()
    return m, s
