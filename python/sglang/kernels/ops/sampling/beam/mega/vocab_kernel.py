# SPDX-License-Identifier: Apache-2.0
"""Cooperative CuTe DSL selection over the full vocabulary.

Each grid row handles one request. It ranks tiles, then expands the winning
tiles in a second radix round using the same candidate storage. If any request
has stop tokens, one CTA per request routes EOS in rank order.
"""

import math

import cutlass
from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64, const_expr, cute

from sglang.kernels.ops.gemm.beam.tiles import LM_HEAD_TILE_N, num_tiles
from sglang.kernels.ops.sampling.beam.common import BLOCK, WARPS_PER_CTA
from sglang.kernels.ops.sampling.beam.launch import (
    BeamSmem,
    add_rn,
    group_arg,
    sub_rn,
    view,
)
from sglang.kernels.ops.sampling.beam.mega.layout import VocabArgs
from sglang.kernels.ops.sampling.beam.mega.native_row_norm import (
    NATIVE_ITEMS_PER_THREAD,
    native_norm,
    raw_logit_key,
)
from sglang.kernels.ops.sampling.beam.radix import (
    AUX_SIZE,
    BINS,
    STATE_SIZE,
    add_hist,
    decode,
    raw_key,
    reset_hist,
    segment_sync,
    select_topk,
    sortable,
    winner_rank,
)


@cute.jit
def _score(z, m, log_sum, prior):
    return sortable(add_rn(prior, sub_rn(sub_rn(z, m), log_sum)))


@cute.jit
def _write(output, pos, key, width, vocab):
    tokens, parents, scores, table, rows, old_kv, new_kv, kv_len, pitch = output
    flat = Int32(0)
    score = Float32(0)
    if key != Uint64(0):
        flat = Int32(~Uint32(key))
        uk = Uint32(key >> Uint64(32))
        score = Float32(
            cutlass.select_(uk <= Uint32(1), Float32(-math.inf), decode(uk))
        )
    row = flat // vocab
    tokens[pos] = Int64(flat % vocab)
    parents[pos] = Int64(row)
    scores[pos] = score
    if (pos < width) & (kv_len > 0):
        kv_base = rows[pos] * pitch
        j = Int32(0)
        while j < kv_len:
            slot = old_kv[row * kv_len + j]
            new_kv[pos * kv_len + j] = slot
            table[kv_base + Int64(j)] = slot
            j += 1


@cute.jit
def _is_stop(stop, nstop, token):
    lo = Int32(0)
    hi = nstop
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if stop[mid] < Int64(token):
            lo = mid + 1
        else:
            hi = mid
    found = Boolean(False)
    if lo < nstop:
        found = stop[lo] == Int64(token)
    return found


@cute.jit
def _route_stops(output, keys, aux, counts, stop, nstop, width, limit, vocab, fin_base):
    """Partition the prefix through the W-th survivor and clear unused slots."""
    t = cute.arch.thread_idx()[0]
    lane = t % 32
    survivors = Int32(0)
    base = Int32(0)
    while (base < limit) & (survivors < width):
        pos = base + t
        valid = pos < limit
        key = Uint64(0)
        eos = Boolean(False)
        if valid:
            key = Uint64(keys[pos])
            eos = _is_stop(stop, nstop, Int32(~Uint32(key)) % vocab)
        mask = cute.arch.vote_ballot_sync(valid & ~eos)
        if lane == 0:
            aux[t // 32] = cute.arch.popc(mask)
        cute.arch.sync_threads()
        before = survivors + cute.arch.popc(mask & ((Int32(1) << lane) - 1))
        for i in cutlass.range_constexpr(WARPS_PER_CTA):
            if i < t // 32:
                before += aux[i]
            survivors += aux[i]
        # Finish all reads before publishing the cutoff beside the warp counts.
        cute.arch.sync_threads()
        if valid & (before < width):
            dst = Int32(cutlass.select_(eos, fin_base + pos - before, before))
            _write(output, dst, key, width, vocab)
            if (~eos) & (before + 1 == width):
                aux[WARPS_PER_CTA] = pos + 1 - width
        cute.arch.sync_threads()
        base += BLOCK
    finished = 2 * width - survivors
    if survivors >= width:
        finished = aux[WARPS_PER_CTA]
        survivors = width
    i = survivors + t
    while i < width:
        _write(output, i, Uint64(0), width, vocab)
        i += BLOCK
    i = finished + t
    while i < 2 * width:
        _write(output, fin_base + i, Uint64(0), width, vocab)
        i += BLOCK
    if t == 0:
        counts[0] = Int64(survivors)
        counts[cute.arch.grid_dim()[1]] = Int64(finished)


class VocabKernel:
    """Compile-time options for one cooperative vocabulary selector."""

    def __init__(self, dtype, *, vocab_size, first_step, vec, pack, partial_vector):
        self.dtype = dtype
        self.vocab_size = vocab_size
        self.tiles_per_row = num_tiles(vocab_size)
        self.nbytes = dtype.width // 8
        self.first_step = first_step
        self.vec = vec
        self.pack = pack
        self.partial_vector = partial_vector

    @cute.kernel
    def mega_beam_vocab_kernel(self, params: tuple):
        block, g, _ = cute.arch.block_idx()
        blocks = cute.arch.grid_dim()[0]
        t = cute.arch.thread_idx()[0]
        lane = t % 32
        first = block * BLOCK + t
        stride = blocks * BLOCK

        width = Int32(group_arg(params, VocabArgs.WIDTH, VocabArgs.STRIDE, g))
        leader = Int32(group_arg(params, VocabArgs.LEADER, VocabArgs.STRIDE, g))
        tail = Int32(group_arg(params, VocabArgs.TAIL, VocabArgs.STRIDE, g))
        nstop = Int32(group_arg(params, VocabArgs.STOP_COUNT, VocabArgs.STRIDE, g))
        stop = view(group_arg(params, VocabArgs.STOPS, VocabArgs.STRIDE, g), Int64)
        cum = view(group_arg(params, VocabArgs.PRIOR, VocabArgs.STRIDE, g), Float32)
        kv_rows = view(group_arg(params, VocabArgs.KV_ROWS, VocabArgs.STRIDE, g), Int64)
        table = view(group_arg(params, VocabArgs.TABLE, VocabArgs.STRIDE, g), Int32)
        scratch = group_arg(params, VocabArgs.SCRATCH, VocabArgs.STRIDE, g)
        offset = group_arg(params, VocabArgs.OFFSET, VocabArgs.STRIDE, g)
        kv_len = Int32(params[VocabArgs.KV_LEN])
        kv_bytes = offset * params[VocabArgs.KV_LEN] * 4
        old_kv = view(params[VocabArgs.OLD_KV] + kv_bytes, Int32)
        new_kv = view(params[VocabArgs.NEW_KV] + kv_bytes, Int32)
        tokens = view(params[VocabArgs.TOKENS] + offset * 8, Int64)
        parents = view(params[VocabArgs.PARENTS] + offset * 8, Int64)
        scores = view(params[VocabArgs.SCORES] + offset * 4, Float32)
        output = (
            tokens,
            parents,
            scores,
            table,
            kv_rows,
            old_kv,
            new_kv,
            kv_len,
            params[VocabArgs.KV_PITCH],
        )
        vocab = Int32(self.vocab_size)
        tiles = Int32(self.tiles_per_row)
        # Native logits can be a [:, :vocab] view of a padded LM head.
        # Only address arithmetic uses the pitch. IDs always use logical V.
        pitch = params[VocabArgs.LOGIT_PITCH]
        target = Int32(cutlass.select_(nstop > 0, 2 * width, width))
        rows = Int32(1) if const_expr(self.first_step) else width
        tile_count = rows * tiles
        tile_target = min(target, tile_count)
        capacity = max(tile_count, tile_target * LM_HEAD_TILE_N)

        keys = view(scratch, Uint64)
        winners = view(scratch + Int64(capacity) * 8, Uint64)
        norm_addr = scratch + Int64(capacity + BINS) * 8
        norms = view(norm_addr, Float32)
        state_addr = norm_addr + Int64(rows) * 8
        state = view(state_addr, Int32)
        if const_expr(not self.first_step):
            # Original decode takes a raw top-2W per parent before applying
            # FP32 normalization. Break rounded ties by raw logit in both
            # radix rounds so an excluded token can never cross that cutoff.
            raw_addr = state_addr + 8 * STATE_SIZE
            values = view(raw_addr, Uint32)
            winning_values = view(raw_addr + Int64(capacity) * 4, Uint32)
        else:
            values = None
            winning_values = None

        smem = BeamSmem()
        hist = smem.allocate_tensor(Int32, cute.make_layout(BINS), byte_alignment=16)
        aux = smem.allocate_tensor(Int32, cute.make_layout(AUX_SIZE), byte_alignment=16)
        warp = smem.allocate_tensor(
            Float32, cute.make_layout(2 * WARPS_PER_CTA), byte_alignment=16
        )
        if const_expr(self.vec == 1):
            partial = smem.allocate_tensor(
                Uint32,
                cute.make_layout(NATIVE_ITEMS_PER_THREAD * WARPS_PER_CTA),
                byte_alignment=16,
            )
        else:
            partial = None
        # Independent histograms let the token round consume the tile round
        # without another grid barrier to clear reused counters.
        i = first
        while i < 2 * STATE_SIZE:
            state[i] = Int32(0)
            i += stride
        reset_hist(hist)
        row = block
        while row < rows:
            input_row = Int32(cutlass.select_(row == 0, leader, tail + row - 1))
            j = t
            while j < kv_len:
                old_kv[row * kv_len + j] = table[
                    kv_rows[row] * params[VocabArgs.KV_PITCH] + Int64(j)
                ]
                j += BLOCK
            logits = view(
                params[VocabArgs.LOGITS] + Int64(input_row) * pitch * self.nbytes,
                self.dtype,
            )
            maxima = view(scratch + Int64(row * tiles) * 8, Uint64)
            m, s = native_norm(
                logits,
                vocab,
                warp,
                partial,
                maxima,
                self.vec,
                self.pack,
                self.partial_vector,
            )
            if t == 0:
                norms[row * 2] = m
                norms[row * 2 + 1] = s
            prior = cum[row]
            i = t
            while i < tiles:
                idx = row * tiles + i
                z = decode(Uint32(Uint64(keys[idx]) >> Uint64(32)))
                if const_expr(self.first_step):
                    # D0 has one parent. Rank its raw tile maxima and
                    # defer the shared score shift until after top-k.
                    uk = sortable(z)
                else:
                    values[idx] = sortable(z)
                    uk = _score(z, m, s, prior)
                keys[idx] = (Uint64(uk) << Uint64(32)) | Uint64(~Uint32(idx))
                add_hist(hist, uk >> Uint32(21))
                i += BLOCK
            row += blocks
        phase = segment_sync(state, Int32(0))
        ntiles, phase = select_topk(
            (state, winners, keys, values, winning_values),
            (hist, aux),
            tile_count,
            tile_target,
            phase,
            tiles,
        )

        self._expand_tiles(
            params[VocabArgs.LOGITS],
            leader,
            tail,
            vocab,
            pitch,
            tiles,
            cum,
            norms,
            keys,
            winners,
            values,
            winning_values,
            tile_target,
            ntiles,
            hist,
        )

        state = view(state_addr + 4 * STATE_SIZE, Int32)
        ntokens, phase = select_topk(
            (state, winners, keys, values, winning_values),
            (hist, aux),
            tile_target * LM_HEAD_TILE_N,
            target,
            Int32(1),
            vocab,
        )
        i = first // 32
        while i < ntokens:
            key = Uint64(winners[i])
            rank = winner_rank(winners, ntokens, i, winning_values, vocab)
            if (lane == 0) & (rank < target):
                # Apply the shared D0 normalization only after ranking. FP32
                # rounding can otherwise turn distinct logits into ties.
                if const_expr(self.first_step):
                    uk = Uint32(key >> Uint64(32))
                    z = Float32(
                        cutlass.select_(uk <= Uint32(1), Float32(-math.inf), decode(uk))
                    )
                    score = _score(z, norms[0], norms[1], cum[0])
                    key = raw_key(score, key)
                if params[VocabArgs.COUNTS] != Int64(0):
                    keys[rank] = key
                else:
                    _write(output, rank, key, width, vocab)
            i += stride // 32
        if params[VocabArgs.COUNTS] != Int64(0):
            phase = segment_sync(state, phase)
            if block == 0:
                counts = view(params[VocabArgs.COUNTS] + Int64(g) * 8, Int64)
                _route_stops(
                    output,
                    keys,
                    aux,
                    counts,
                    stop,
                    nstop,
                    width,
                    target,
                    vocab,
                    # tokens/parents/scores already include offset, so cand_2w_offsets
                    # starts at TOTAL_WIDTH + 2 * offset for this group.
                    Int32(params[VocabArgs.TOTAL_WIDTH] + offset),
                )

    @cute.jit
    def _expand_tiles(
        self,
        logits_addr,
        leader,
        tail,
        vocab,
        pitch,
        tiles,
        cum,
        norms,
        keys,
        winners,
        values,
        winning_values,
        tile_target,
        ntiles,
        hist,
    ):
        first = cute.arch.block_idx()[0] * BLOCK + cute.arch.thread_idx()[0]
        lane = first % 32
        stride = cute.arch.grid_dim()[0] * BLOCK
        # Expand each chosen tile with one warp. Padding sorts below every
        # real token including -inf. The final tie breaker is the flat ID.
        reset_hist(hist)
        i = first // 32
        while i < ntiles:
            rank = i
            if ntiles != tile_target:
                rank = winner_rank(winners, ntiles, i, winning_values, tiles)
            if rank < tile_target:
                tile = Int32(~Uint32(winners[i]))
                row = tile // tiles
                input_row = Int32(cutlass.select_(row == 0, leader, tail + row - 1))
                logits = view(
                    logits_addr + Int64(input_row) * pitch * self.nbytes,
                    self.dtype,
                )
                m = norms[2 * row]
                s = norms[2 * row + 1]
                prior = cum[row]
                for k in cutlass.range_constexpr(LM_HEAD_TILE_N // 32):
                    j = lane + k * 32
                    col = tile % tiles * LM_HEAD_TILE_N + j
                    dst = rank * LM_HEAD_TILE_N + j
                    if col < vocab:
                        z = Float32(logits[col])
                        raw = raw_logit_key(z)
                        if const_expr(self.first_step):
                            uk = raw
                        else:
                            uk = _score(z, m, s, prior)
                            values[dst] = raw
                        uk = max(uk, Uint32(1))
                        flat = row * vocab + col
                        keys[dst] = (Uint64(uk) << Uint64(32)) | Uint64(~Uint32(flat))
                        add_hist(hist, uk >> Uint32(21))
                    else:
                        keys[dst] = Uint64(0)
            i += stride // 32
