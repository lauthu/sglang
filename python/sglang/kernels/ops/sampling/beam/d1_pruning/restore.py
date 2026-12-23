# SPDX-License-Identifier: Apache-2.0
"""Restore dense D1 tile order and certify the retained parents before Mega."""

import math

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from quack.utils import f32x2_to_i64

from sglang.kernels.ops.sampling.beam.common import BLOCK, WARPS_PER_CTA
from sglang.kernels.ops.sampling.beam.d1_pruning.rank import hidden_vector
from sglang.kernels.ops.sampling.beam.launch import add_rn, sub_rn
from sglang.kernels.ops.sampling.beam.online_lse import reduce_row


@cute.jit
def _count_above(
    logits, prefix, prior, ptr, children, row, cutoff, mx, lse, hits, physical
):
    """Count strict, finite successes using Mega's exact score expression."""
    t = cute.arch.thread_idx()[0]
    p = Int32(prefix[row, 0])
    begin = ptr[p]
    degree = ptr[p + 1] - begin
    base = prior[row]
    source = row
    if const_expr(physical is not None):
        source = physical[row]
    # Keep a strict margin over the sentinel used for omitted rows.
    threshold = Float32(math.inf)
    if cutoff <= Float32(math.inf):  # NaN must fail closed.
        threshold = cute.arch.fmax(cutoff, Float32(-1.0e9))
    n = Int32(0)
    for i in cutlass.range(t, degree, BLOCK):
        z = logits[source, children[begin + i]]
        score = add_rn(base, sub_rn(sub_rn(z, mx), lse))
        n += Int32((score > threshold) & (score < Float32(math.inf)))
    n = cute.arch.warp_redux_sync(n, "add")
    if t % 32 == 0:
        hits[t // 32] = n
    cute.arch.sync_threads()
    if t < 32:
        n = Int32(0)
        if t < WARPS_PER_CTA:
            n = hits[t]
        n = cute.arch.warp_redux_sync(n, "add")
    return n


@cute.jit
def _record_hits(n, width, kept, invalid, route, scratch, branches):
    # Only W strict hits are needed. Capping each contribution bounds
    # the low word by W*W. The high word counts completed CTAs.
    delta = Int64(1 << 32) + Int64(min(n, width))
    old = cute.arch.atomic_add(scratch.iterator, delta, sem="relaxed", scope="gpu")
    state = old + delta
    if (state >> Int64(32)) == Int64(kept):
        decision = Int32(0) if Int32(state) >= width else Int32(2)
        if invalid[0] != 0:
            decision = Int32(1)
        route[0] = decision
        branches[0] = Uint8(decision == 1)  # Full projection.
        branches[1] = Uint8(decision == 2)  # Complete only the omitted parents.
        # Each graph owns one zero-initialized word. Its next replay is serial.
        cute.arch.atomic_exch(scratch.iterator, Int64(0), sem="relaxed", scope="gpu")


class PruningRestore:
    """Bind the vocabulary split and retained count before graph capture."""

    def __init__(self, tiles, first, sid_tiles, kept):
        self.tiles = tiles
        self.first = first
        self.sid_tiles = sid_tiles
        self.kept = kept

    @cute.kernel
    def gather_omitted(self, ids, hidden, omitted):
        i = cute.arch.block_idx()[0]
        t = cute.arch.thread_idx()[0]
        rank = self.kept + i
        v = cute.make_rmem_tensor(4, Uint32)
        for j in cutlass.range(t, hidden.shape[1] // 8, BLOCK, unroll_full=True):
            if rank < ids.shape[0]:
                cute.autovec_copy(hidden_vector(hidden, ids[rank], j), v)
            else:
                v.fill(Uint32(0))
            cute.autovec_copy(v, hidden_vector(omitted, i, j))

    @cute.jit
    def _restore(self, sid, rest, out, row, source, staged):
        """Interleave one compacted row with its original SID band."""
        t = cute.arch.thread_idx()[0]
        for j in cutlass.range_constexpr((self.tiles + BLOCK - 1) // BLOCK):
            i = t + j * BLOCK
            if i < self.tiles:
                word = Int64(0)
                if i < self.first:
                    word = rest[source, i]
                elif i < self.first + self.sid_tiles:
                    word = sid[row, i - self.first]
                else:
                    word = rest[source, i - self.sid_tiles]
                out[row, i] = word
                if const_expr(staged is not None):
                    staged[i] = word

    @cute.kernel
    def patch_omitted(self, ids, first, missing, stats):
        i = cute.arch.block_idx()[0]
        self._restore(first, missing, stats, ids[self.kept + i], i, None)

    @cute.kernel
    def restore_count_and_route(
        self,
        ids,
        first,
        rest,
        stats,
        logits,
        prefix,
        prior,
        ptr,
        children,
        cutoff,
        invalid,
        route,
        scratch,
        branches,
        physical=None,
    ):
        rank = cute.arch.block_idx()[0]
        row = ids[rank]
        width = cute.arch.grid_dim()[0]
        t = cute.arch.thread_idx()[0]
        smem = cutlass.memory.SmemAllocator()
        staged = smem.allocate_tensor(
            Int64, cute.make_layout(self.tiles), byte_alignment=8
        )
        warp = smem.allocate_tensor(
            Float32, cute.make_layout(2 * WARPS_PER_CTA), byte_alignment=8
        )
        hits = smem.allocate_tensor(
            Int32, cute.make_layout(WARPS_PER_CTA), byte_alignment=4
        )
        if rank >= self.kept:
            # Suppress the omitted row until a repair overwrites its stats.
            dead = f32x2_to_i64(Float32(1.0e10), Float32(1.0))
            for i in cutlass.range(t, self.tiles, BLOCK, unroll_full=True):
                stats[row, i] = dead
        else:
            # Each thread stages exactly the tiles it reads in reduce_row.
            # Use the selector's row reduction without rereading global memory.
            self._restore(first, rest, stats, row, rank, staged)
            pairs = cute.recast_tensor(staged, Float32)
            mx, lse = reduce_row(pairs, Int32(0), warp, self.tiles)
            n = _count_above(
                logits,
                prefix,
                prior,
                ptr,
                children,
                row,
                cutoff[0],
                mx,
                lse,
                hits,
                physical,
            )
            if t == 0:
                _record_hits(
                    n, width, Int32(self.kept), invalid, route, scratch, branches
                )
