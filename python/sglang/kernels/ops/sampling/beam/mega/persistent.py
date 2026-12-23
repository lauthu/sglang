# SPDX-License-Identifier: Apache-2.0
"""Persistent trie decoding. Each resident CTA team owns one request at a time."""

import math

import cutlass
from cutlass import Float32, Int32, Int64, Uint64, const_expr, cute

from sglang.kernels.ops.sampling.beam.common import BLOCK
from sglang.kernels.ops.sampling.beam.launch import BeamSmem, view
from sglang.kernels.ops.sampling.beam.mega.layout import TrieDecodeArgs as Decode
from sglang.kernels.ops.sampling.beam.mega.trie_kernel import (
    _decode_views,
    _emit_winner,
    _score_parent,
)
from sglang.kernels.ops.sampling.beam.radix import (
    AUX_SIZE,
    BINS,
    NEXT_REQUEST,
    STATE_SIZE,
    reset_hist,
    segment_sync,
    select_topk,
    sortable,
)


class PersistentTrie:
    """D1 always remaps one KV slot. Final D2 uses dense or CSR children."""

    def __init__(self, final: bool, sparse: bool):
        self.final = final
        self.sparse = sparse

    @cute.kernel
    def decode(self, params: tuple):
        smem = BeamSmem()
        if const_expr(len(params) == Decode.COUNT):
            self._team(params, smem)
        else:
            # The end of the descriptor table holds the CTA boundaries.
            groups = Int32(params[-1])
            capacity = cute.arch.grid_dim()[0]
            block = cute.arch.block_idx()[0]
            starts = view(params[Decode.HEADER], Int64)
            base = groups * Decode.STRIDE
            lo = Int32(0)
            hi = min(groups, capacity)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if Int32(starts[base + mid]) <= block:
                    lo = mid
                else:
                    hi = mid
            begin = Int32(starts[base + lo])
            end = Int32(starts[base + hi])
            team = (block - begin, end - begin)
            states = view(params[Decode.STATE], Int32)
            t = cute.arch.thread_idx()[0]
            # The final grid-stride increment can exceed INT32_MAX even
            # when every valid state index fits in a signed 32-bit word.
            i = Int64(block * BLOCK + t)
            while i < Int64(groups) * STATE_SIZE:
                states[i] = Int32(0)
                i += Int64(capacity * BLOCK)
            segment_sync(states, Int32(0))
            # Above capacity every team is a single CTA. The first wave is
            # assigned directly, then the first idle CTA takes the next request.
            slot = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)
            group = lo
            while group < groups:
                self._team(params[:-1], smem, group, team)
                group = groups
                if groups > capacity:
                    if t == 0:
                        slot[0] = capacity + cute.arch.atomic_add(
                            states.iterator + NEXT_REQUEST,
                            Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )
                    cute.arch.sync_threads()
                    group = slot[0]
                    cute.arch.sync_threads()

    @cute.jit
    def _team(self, params, smem: cutlass.Constexpr, group=None, team=None):
        t = cute.arch.thread_idx()[0]
        if const_expr(team is None):
            bx, group, _ = cute.arch.block_idx()
            blocks = cute.arch.grid_dim()[0]
        else:
            bx, blocks = team
        first = bx * BLOCK + t
        stride = blocks * BLOCK

        request, trie, projection, kv, output, buffers = _decode_views(params, group)
        state, winners, keys, raw, raw_winners = buffers
        width, c = request[2], trie[0]
        # Descriptor-backed teams reuse histogram storage for packed winners.
        words = BINS if const_expr(team is None) else 2 * BINS
        hist = smem.allocate_tensor(Int32, cute.make_layout(words), byte_alignment=16)
        warp = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=8)
        aux = smem.allocate_tensor(Int32, cute.make_layout(AUX_SIZE), byte_alignment=4)
        base = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)

        # Reset private state inside the launch so graph replay needs no memset.
        neg = sortable(Float32(-math.inf))
        lower = min(width, c)
        if const_expr(team is None):
            for i in cutlass.range(first, STATE_SIZE, stride):
                state[i] = Int32(0)
            reset_hist(hist)
            phase = segment_sync(state, Int32(0))
        else:
            reset_hist(hist)
            phase = Int32(1)
        for row in cutlass.range(bx, width, blocks):
            _score_parent(
                row,
                request,
                trie,
                projection,
                kv,
                buffers,
                (warp, base, hist),
                lower,
                neg,
                self.final,
                self.sparse,
            )
        kept, phase = select_topk(
            buffers, (hist, aux), Int32(-1), width, phase, c, team
        )
        if const_expr(team is not None):
            # Each warp scans all kept keys. Stage them once per CTA after
            # select_topk's team barrier. Raw tie breakers stay in global memory.
            cached = cute.recast_tensor(hist, Uint64)
            for i in cutlass.range(t, kept, BLOCK):
                cached[i] = Uint64(winners[i])
            cute.arch.sync_threads()
            buffers = (state, cached, keys, raw, raw_winners)
        # Raw logits break score ties within each parent.
        # Preserve that order even if distinct logits round to the same score.
        for i in cutlass.range(first // 32, kept, stride // 32):
            _emit_winner(
                i,
                kept,
                request,
                trie,
                kv,
                output,
                buffers,
                neg,
                self.final,
                self.sparse,
            )
