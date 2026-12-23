# SPDX-License-Identifier: Apache-2.0
"""Segmented radix selection for the cooperative CuTe beam kernels.

Each CTA team selects winners for one request at a time. Each CTA contributes
to the request's first score histogram while producing keys. All CTAs in the
team find the boundary digit independently from that histogram.

Counts fit Int32. A request has at most 2048 * 16384 trie slots or
ceil(INT32_MAX / 128) + 255 vocabulary tiles. Keys need unsigned ordering
across the FP32 sign boundary, including after a load inside a dynamic loop.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32, Uint64, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.sampling.beam.common import BLOCK, WARPS_PER_CTA
from sglang.kernels.ops.sampling.beam.launch import _asm, _grid_barrier_address

BINS = 2048
_BINS_PER_THREAD = BINS // BLOCK

# The first entries hold per-warp totals. The remaining three communicate
# the chosen digit, its remaining rank and the number of keys in that bin.
CUTOFF_DIGIT = WARPS_PER_CTA
CUTOFF_NEED = CUTOFF_DIGIT + 1
CUTOFF_COUNT = CUTOFF_NEED + 1
AUX_SIZE = CUTOFF_COUNT + 1

# Compacted length, winner count, six digit histograms, queue, barrier.
# Only the first group's queue word is used, to claim overflow requests.
NEXT_REQUEST = 2 + 6 * BINS
STATE_SIZE = NEXT_REQUEST + 2


@dsl_user_op
def sortable(v: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            "{ .reg .b32 b; .reg .pred p; mov.b32 b, $1; setp.lt.s32 p, b, 0; @p not.b32 $0, b; @!p or.b32 $0, b, 0x80000000; }",
            "=r,f",
            [Float32(v).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def decode(k: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            "{ .reg .b32 b; .reg .pred p; setp.lt.s32 p, $1, 0; @p and.b32 b, $1, 0x7fffffff; @!p not.b32 b, $1; mov.b32 $0, b; }",
            "=f,r",
            [Uint32(k).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_up_add_scan_i32(val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            "{\n"
            "  .reg .s32 acc, tmp;\n"
            "  .reg .pred p;\n"
            "  mov.s32 acc, $1;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 1, 0, 0xffffffff;  @p add.s32 acc, acc, tmp;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 2, 0, 0xffffffff;  @p add.s32 acc, acc, tmp;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 4, 0, 0xffffffff;  @p add.s32 acc, acc, tmp;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 8, 0, 0xffffffff;  @p add.s32 acc, acc, tmp;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 16, 0, 0xffffffff; @p add.s32 acc, acc, tmp;\n"
            "  mov.s32 $0, acc;\n"
            "}",
            "=r,r",
            [Int32(val).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def segment_sync(state, phase, team=None):
    """Initialize across the grid, then rendezvous only within a request."""
    x, y, _ = cute.arch.block_idx()
    blocks, groups, _ = cute.arch.grid_dim()
    cute.arch.sync_threads()
    if cute.arch.thread_idx()[0] == 0:
        if phase == 0:
            # The per-request state is still being cleared. Use CUDA's grid
            # barrier for this first rendezvous. The sum of the increments
            # toggles the high bit exactly when the last block arrives.
            barrier = cute.make_ptr(
                Int32, _grid_barrier_address(), cute.AddressSpace.gmem, assumed_align=4
            )
            increment = Int32(1)
            if (x == 0) & (y == 0):
                increment = Int32(Uint32(0x80000001) - Uint32(blocks * groups))
            before = cute.arch.atomic_add(
                barrier, increment, sem="release", scope="gpu"
            )
            observed = cute.arch.load(barrier, Int32, sem="acquire", scope="gpu")
            while (observed ^ before) >= 0:
                observed = cute.arch.load(barrier, Int32, sem="acquire", scope="gpu")
        else:
            # Different requests can take different numbers of passes.
            # A monotone target avoids racing a reset against late readers.
            if const_expr(team is not None):
                blocks = team[1]
            counter = state.iterator + (STATE_SIZE - 1)
            cute.arch.atomic_add(counter, Int32(1), sem="acq_rel", scope="gpu")
            arrived = cute.arch.load(counter, Int32, sem="acquire", scope="gpu")
            while arrived < blocks * phase:
                arrived = cute.arch.load(counter, Int32, sem="acquire", scope="gpu")
    cute.arch.sync_threads()
    return phase + 1


@cute.jit
def raw_key(raw, key):
    return (Uint64(raw) << Uint64(32)) | Uint64(Uint32(key))


@cute.jit
def winner_rank(winners, kept, index, raw, row_size):
    """Warp rank of one key in the (possibly overfull) boundary bucket."""
    mine = Uint64(winners[index])
    if const_expr(raw is not None):
        # Equal rounded scores within a parent are still ordered by the
        # original logit. Every key in this interval has my score and row.
        top = mine + Uint64((~Uint32(mine)) % Uint32(row_size))
        bottom = top - Uint64(row_size - 1)
        my_raw = raw_key(Uint32(raw[index]), mine)
    greater = Int32(0)
    i = cute.arch.thread_idx()[0] % 32
    while i < kept:
        other = Uint64(winners[i])
        ahead = other > mine
        if const_expr(raw is not None):  # noqa: SIM102
            if (other >= bottom) & (other <= top):
                ahead = raw_key(Uint32(raw[i]), other) > my_raw
        greater += Int32(ahead)
        i += 32
    return cute.arch.warp_redux_sync(greater, "add")


@cute.jit
def reset_hist(hist):
    t = cute.arch.thread_idx()[0]
    for j in cutlass.range_constexpr(_BINS_PER_THREAD):
        hist[t + j * BLOCK] = Int32(0)
    cute.arch.sync_threads()


@cute.jit
def add_hist(hist, digit):
    cute.arch.atomic_add(
        hist.iterator + Int32(digit), Int32(1), sem="relaxed", scope="cta"
    )


@cute.jit
def publish(hist, state, offset=2):
    cute.arch.sync_threads()
    t = cute.arch.thread_idx()[0]
    for j in cutlass.range_constexpr(_BINS_PER_THREAD):
        i = t + j * BLOCK
        count = hist[i]
        if count != 0:
            cute.arch.atomic_add(
                state.iterator + (offset + i), count, sem="relaxed", scope="gpu"
            )


@cute.jit
def _choose(state, offset, need, hist, aux):
    """Return the descending boundary digit, remaining rank and bin size."""
    t = cute.arch.thread_idx()[0]
    warp = t // 32
    for j in cutlass.range_constexpr(_BINS_PER_THREAD):
        k = t + j * BLOCK
        hist[k] = state[offset + BINS - 1 - k]
    cute.arch.sync_threads()

    counts = cute.make_rmem_tensor(_BINS_PER_THREAD, Int32)
    total = Int32(0)
    for j in cutlass.range_constexpr(_BINS_PER_THREAD):
        count = hist[_BINS_PER_THREAD * t + j]
        counts[j] = count
        total += count
    inclusive = shfl_up_add_scan_i32(total)
    if t % 32 == 31:
        aux[warp] = inclusive
    cute.arch.sync_threads()

    before = inclusive - total
    for j in cutlass.range_constexpr(WARPS_PER_CTA):
        if warp > j:
            before += aux[j]
    if (before < need) & (need <= before + total):
        remaining = need - before
        for j in cutlass.range_constexpr(_BINS_PER_THREAD):
            if (remaining > 0) & (remaining <= counts[j]):
                aux[CUTOFF_DIGIT] = BINS - 1 - (_BINS_PER_THREAD * t + j)
                aux[CUTOFF_NEED] = remaining
                aux[CUTOFF_COUNT] = counts[j]
            remaining -= counts[j]
    cute.arch.sync_threads()
    return aux[CUTOFF_DIGIT], aux[CUTOFF_NEED], aux[CUTOFF_COUNT]


@cute.jit
def _team_coords(team):
    if const_expr(team is None):
        return cute.arch.block_idx()[0], cute.arch.grid_dim()[0]
    else:
        return team


@cute.jit
def _refine(
    workspace,
    phase,
    need,
    kept,
    min_pass: cutlass.Constexpr,
    passes: cutlass.Constexpr,
    raw=None,
    lower=None,
    upper=None,
    team=None,
):
    """Consume 11/11/10 bits of each 32-bit half, most significant first."""
    keys, state, n, w, hist, aux = workspace
    bx, blocks = _team_coords(team)
    first = bx * BLOCK + cute.arch.thread_idx()[0]
    stride = blocks * BLOCK
    prefix = Uint64(0)
    index = Int32(0)
    while (index < passes) & ((index < min_pass) | (kept > BINS)):
        # Together these give 53, 42, 32, 21, 10, 0.
        shift = ((5 - index) * 32) // 3
        previous = ((6 - index) * 32) // 3
        slot = index
        if const_expr(raw is not None):
            # Raw digits start after the three score passes and the parent
            # pass. The last four slots recycle earlier score histograms.
            slot = (index + 4) % 6
        offset = 2 + slot * BINS
        if const_expr(raw is not None):
            if index >= 2:
                i = first
                while i < BINS:
                    state[offset + i] = Int32(0)
                    i += stride
                phase = segment_sync(state, phase, team)

        # The producer has already populated the first score histogram.
        if index > (0 if const_expr(raw is None) else -1):
            reset_hist(hist)
            mask = Uint64(0)
            if index > 0:
                mask = (~Uint64(0)) << Uint64(previous)
            digit_mask = (Int32(1) << (previous - shift)) - 1
            i = first
            while i < n:
                key = Uint64(keys[i])
                if const_expr(raw is not None):
                    if (key >= lower) & (key <= upper):
                        ordered = raw_key(raw[i], key)
                        if (ordered & mask) == prefix:
                            add_hist(hist, Int32(ordered >> Uint64(shift)) & digit_mask)
                else:
                    if (key & mask) == prefix:
                        add_hist(hist, Int32(key >> Uint64(shift)) & digit_mask)
                i += stride
            publish(hist, state, offset)
            phase = segment_sync(state, phase, team)
        digit, need, equal = _choose(state, offset, need, hist, aux)
        prefix = prefix | (Uint64(digit) << Uint64(shift))
        kept = w - need + equal
        index += 1
    return prefix, need, kept, phase


@cute.jit
def select_topk(
    buffers,
    shared,
    n,
    w,
    phase,
    row_size=None,
    team=None,
    min_pass: cutlass.Constexpr = 2,
):
    """Publish the initial histogram and collect at most BINS top-w candidates."""
    state, winners, keys = buffers[:3]
    hist, aux = shared
    raw_values = raw_winners = None
    if const_expr(row_size is not None):
        raw_values, raw_winners = buffers[3:]
    publish(hist, state)
    bx, blocks = _team_coords(team)
    first = bx * BLOCK + cute.arch.thread_idx()[0]
    stride = blocks * BLOCK
    phase = segment_sync(state, phase, team)
    if n < 0:
        n = state[0]

    # Decode with raw values orders by score, parent, raw logit and index.
    # For all other paths the inverted flat index resolves score ties.
    workspace = (keys, state, n, w, hist, aux)
    cutoff, need, kept, phase = _refine(
        workspace,
        phase,
        w,
        w,
        min_pass,
        3 if const_expr(raw_values is not None) else 6,
        team=team,
    )
    row_top = Uint64(0)
    raw_cutoff = Uint64(0)
    if const_expr(raw_values is not None):
        if kept > BINS:
            # Isolate the one parent that contains the boundary score tie.
            offset = Int32(2 + 3 * BINS)
            reset_hist(hist)
            i = first
            while i < n:
                key = Uint64(keys[i])
                if (key >> Uint64(32)) == (cutoff >> Uint64(32)):
                    parent = Int32(~Uint32(key)) // row_size
                    add_hist(hist, BINS - 1 - parent)
                i += stride
            publish(hist, state, offset)
            phase = segment_sync(state, phase, team)
            digit, need, equal = _choose(state, offset, need, hist, aux)
            kept = w - need + equal
            row_top = cutoff | Uint64(~Uint32((BINS - 1 - digit) * row_size))
            cutoff = row_top - Uint64(row_size - 1)
            raw_cutoff, need, kept, phase = _refine(
                workspace,
                phase,
                need,
                kept,
                0,
                6,
                raw_values,
                cutoff,
                row_top,
                team,
            )

    i = first
    while i < n:
        key = Uint64(keys[i])
        take = key >= cutoff
        if const_expr(raw_values is not None):
            if take & (key <= row_top):
                take = raw_key(raw_values[i], key) >= raw_cutoff
        if take:
            pos = cute.arch.atomic_add(
                state.iterator + 1, Int32(1), sem="relaxed", scope="gpu"
            )
            if pos < kept:
                winners[pos] = key
                if const_expr(raw_values is not None):
                    raw_winners[pos] = raw_values[i]
        i += stride
    phase = segment_sync(state, phase, team)
    return kept, phase
