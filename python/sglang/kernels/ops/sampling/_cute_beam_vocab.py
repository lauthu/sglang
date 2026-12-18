# SPDX-License-Identifier: Apache-2.0
"""Cooperative full-vocabulary selection, one segment per request.

Each segment first ranks 128-column tiles, then expands only the winning
tiles. The two radix rounds reuse candidate storage. A single CTA routes
EOS in rank order when any group in the launch has stop tokens.
"""

import math

import cutlass
import torch
from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64, const_expr, cute

from sglang.kernels.ops.sampling._cute_beam import (
    add_rn,
    compile_beam,
    group_arg,
    reduce_row,
    sub_rn,
    view,
)
from sglang.kernels.ops.sampling._cute_beam_radix import (
    BINS,
    STATE_SIZE,
    add_hist,
    decode,
    publish,
    raw_key,
    reset_hist,
    segment_sync,
    select_topk,
    sortable,
)
from sglang.kernels.ops.sampling._cute_beam_row_norm import (
    VocabNormProbe,
    native_norm,
    raw_norm,
    raw_tile,
)
from sglang.kernels.ops.sampling._cute_beam_row_stats import _TORCH_TO_CUTE_DTYPE
from sglang.kernels.ops.sampling._single_beam import MAX_GROUPS, NUM_TILES

_COMMON = 14
_STRIDE = 10
_ARGS = _COMMON + MAX_GROUPS * _STRIDE


@cute.jit
def _score(z, m, log_sum, prior, native: cutlass.Constexpr):
    score = add_rn(prior, sub_rn(sub_rn(z, m), log_sum))
    if const_expr(not native):  # noqa: SIM102
        # Native decode preserves the arithmetic for fully masked rows.
        if (z == Float32(-math.inf)) | (prior == Float32(-math.inf)):
            score = Float32(-math.inf)
    return sortable(score)


@cute.jit
def _winner_rank(winners, kept, index, raw, row_size):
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
        for i in cutlass.range_constexpr(8):
            if i < t // 32:
                before += aux[i]
            survivors += aux[i]
        # Finish all reads before publishing the cutoff beside the warp counts.
        cute.arch.sync_threads()
        if valid & (before < width):
            dst = Int32(cutlass.select_(eos, fin_base + pos - before, before))
            _write(output, dst, key, width, vocab)
            if (~eos) & (before + 1 == width):
                aux[8] = pos + 1 - width
        cute.arch.sync_threads()
        base += 256
    finished = 2 * width - survivors
    if survivors >= width:
        finished = aux[8]
        survivors = width
    i = survivors + t
    while i < width:
        _write(output, i, Uint64(0), width, vocab)
        i += 256
    i = finished + t
    while i < 2 * width:
        _write(output, fin_base + i, Uint64(0), width, vocab)
        i += 256
    if t == 0:
        counts[0] = Int64(survivors)
        counts[cute.arch.grid_dim()[1]] = Int64(finished)


class VocabKernel:
    def __init__(
        self, dtype, default_vocab, first, native, aligned, device_id, partial_vector
    ):
        self.dtype = _TORCH_TO_CUTE_DTYPE[dtype]
        self.nbytes = self.dtype.width // 8
        self.default_vocab = default_vocab
        self.first = first
        self.native = native
        self.vec = 16 // self.nbytes if aligned else 1
        self.pack = 2 if torch.cuda.get_device_capability(device_id)[0] >= 10 else 1
        self.partial_vector = partial_vector
        self._probe = VocabNormProbe(self.dtype, self.vec, self.pack, partial_vector)
        self._compiled = None

    def probe(self, logits, out):
        fn = compile_beam(self._probe.prefill, 2, logits.device)
        if fn is None:
            raise RuntimeError("Unable to build vocabulary prefill calibration")
        fn.launch(
            [logits.data_ptr(), out.data_ptr()], (len(logits), 3), cooperative=False
        )

    def probe_norm(self, logits, out):
        fn = compile_beam(self._probe.native, 4, logits.device)
        if fn is None:
            raise RuntimeError("Unable to build vocabulary row calibration")
        fn.launch(
            [logits.data_ptr(), out.data_ptr(), logits.shape[1], logits.stride(0)],
            (len(logits), 1),
            cooperative=False,
        )

    def prepare(self, device):
        """Keep the selector ready for a first call inside graph capture."""
        if self._compiled is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            # Native rows keep 64 values per lane live. Use the register
            # budget for two resident CTAs per SM on this path.
            self._compiled = compile_beam(
                self.single_beam_vocab_kernel,
                _ARGS,
                device,
                min_blocks_per_mp=2 if self.native else 0,
            )
        return self._compiled is not None

    def select(
        self,
        logits,
        stats,
        cum,
        stops,
        table,
        rows,
        kv,
        out,
        scores,
        scratch,
        layout,
        mode,
    ):
        if self._compiled is None and not self.prepare(logits.device):
            return False
        fn = self._compiled
        groups = len(cum)
        blocks = min(fn.capacity // groups, max(32, max(r[0] for r in layout)))
        if not blocks:
            return False

        vocab = logits.shape[1]
        w = sum(group[0] for group in layout)
        n = scores.numel()
        kv_len = kv.shape[2] if kv is not None else 0
        args = [
            logits.data_ptr(),
            stats.data_ptr() if stats is not None else 0,
            vocab,
            mode,
            kv.data_ptr() if kv_len else 0,
            kv.data_ptr() + 4 * w * kv_len if kv_len else 0,
            kv_len,
            table.shape[1] if kv_len else 0,
            out.data_ptr(),
            out.data_ptr() + 8 * n,
            scores.data_ptr(),
            out.data_ptr() + 16 * n if stops else 0,
            w,
            logits.stride(0),
        ]
        # Each group may own independent device allocations. Pass their addresses
        # and offsets by value. No GPU-side packing or descriptor copy is needed.
        stop_iter = iter(stops)
        for i, group in enumerate(layout):
            width, leader, tail, nstop, kv_start, workspace, offset = group
            args.extend(
                (
                    width,
                    leader,
                    tail,
                    nstop,
                    next(stop_iter).data_ptr() if nstop else 0,
                    cum[i].data_ptr(),
                    rows[i].data_ptr() if kv_len else 0,
                    table.data_ptr() + 4 * kv_start if kv_len else 0,
                    scratch.data_ptr() + 8 * workspace,
                    offset,
                )
            )
        args.extend([0] * (_ARGS - len(args)))
        fn.launch(args, (blocks, groups))
        return True

    @cute.kernel
    def single_beam_vocab_kernel(self, params: tuple):
        block, g, _ = cute.arch.block_idx()
        blocks = cute.arch.grid_dim()[0]
        t = cute.arch.thread_idx()[0]
        lane = t % 32
        first = block * 256 + t
        stride = blocks * 256

        width = Int32(group_arg(params, _COMMON, _STRIDE, g))
        leader = Int32(group_arg(params, _COMMON + 1, _STRIDE, g))
        tail = Int32(group_arg(params, _COMMON + 2, _STRIDE, g))
        nstop = Int32(group_arg(params, _COMMON + 3, _STRIDE, g))
        stop = view(group_arg(params, _COMMON + 4, _STRIDE, g), Int64)
        cum = view(group_arg(params, _COMMON + 5, _STRIDE, g), Float32)
        kv_rows = view(group_arg(params, _COMMON + 6, _STRIDE, g), Int64)
        table = view(group_arg(params, _COMMON + 7, _STRIDE, g), Int32)
        scratch = group_arg(params, _COMMON + 8, _STRIDE, g)
        offset = group_arg(params, _COMMON + 9, _STRIDE, g)
        mode = Int32(params[3])
        kv_len = Int32(params[6])
        old_kv = view(params[4] + offset * params[6] * 4, Int32)
        new_kv = view(params[5] + offset * params[6] * 4, Int32)
        tokens = view(params[8] + offset * 8, Int64)
        parents = view(params[9] + offset * 8, Int64)
        scores = view(params[10] + offset * 4, Float32)
        output = (
            tokens,
            parents,
            scores,
            table,
            kv_rows,
            old_kv,
            new_kv,
            kv_len,
            params[7],
        )
        vocab = Int32(params[2])
        tiles = (vocab - 1) // 128 + 1
        if const_expr(self.default_vocab):
            vocab = Int32(NUM_TILES * 128)
            tiles = Int32(NUM_TILES)
        # Native logits can be a [:, :vocab] view of a padded LM head.
        # Only address arithmetic uses the pitch. IDs always use logical V.
        pitch = params[13] if const_expr(self.native) else Int64(vocab)
        target = Int32(cutlass.select_(nstop > 0, 2 * width, width))
        rows = Int32(1) if const_expr(self.first) else width
        tile_count = rows * tiles
        tile_target = min(target, tile_count)
        capacity = max(tile_count, tile_target * 128)

        keys = view(scratch, Uint64)
        winners = view(scratch + Int64(capacity) * 8, Uint64)
        norm_addr = scratch + Int64(capacity + BINS) * 8
        norms = view(norm_addr, Float32)
        state_addr = norm_addr + Int64(rows) * 8
        if const_expr(self.first):
            raw_stats = view(state_addr, Float32)
            state_addr += Int64(tiles) * 8
        state = view(state_addr, Int32)
        if const_expr(not self.first):
            # Original decode takes a raw top-2W per parent before applying
            # FP32 normalization. Break rounded ties by raw logit in both
            # radix rounds so an excluded token can never cross that cutoff.
            raw_addr = state_addr + 8 * STATE_SIZE
            values = view(raw_addr, Uint32)
            winning_values = view(raw_addr + Int64(capacity) * 4, Uint32)
        else:
            values = None
            winning_values = None

        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout(BINS), byte_alignment=16)
        aux = smem.allocate_tensor(Int32, cute.make_layout(11), byte_alignment=16)
        warp = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)
        if const_expr(self.native and self.vec == 1):
            partial = smem.allocate_tensor(
                Uint32, cute.make_layout(512), byte_alignment=16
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
        if const_expr(self.first):
            logits = view(
                params[0] + Int64(leader) * Int64(vocab) * self.nbytes, self.dtype
            )
            i = first // 32
            while i < tiles:
                m, s = raw_tile(logits, i, vocab, mode)
                if lane == 0:
                    raw_stats[i * 2] = m
                    raw_stats[i * 2 + 1] = s
                    uk = sortable(m)
                    keys[i] = (Uint64(uk) << Uint64(32)) | Uint64(~Uint32(i))
                    add_hist(hist, uk >> Uint32(21))
                i += stride // 32
        else:
            row = block
            while row < rows:
                input_row = Int32(cutlass.select_(row == 0, leader, tail + row - 1))
                j = t
                while j < kv_len:
                    old_kv[row * kv_len + j] = table[
                        kv_rows[row] * params[7] + Int64(j)
                    ]
                    j += 256

                if const_expr(self.native):
                    logits = view(
                        params[0] + Int64(input_row) * pitch * self.nbytes,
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
                else:
                    stats = view(params[1], Float32)
                    stats_offset = Int64(input_row) * Int64(tiles)
                    m, s = reduce_row(stats, stats_offset, warp, mode, tiles)
                if t == 0:
                    norms[row * 2] = m
                    norms[row * 2 + 1] = s
                prior = cum[row]
                i = t
                while i < tiles:
                    idx = row * tiles + i
                    if const_expr(self.native):
                        z = decode(Uint32(Uint64(keys[idx]) >> Uint64(32)))
                    else:
                        z = stats[(stats_offset + Int64(i)) * 2]
                    values[idx] = sortable(z)
                    uk = _score(z, m, s, prior, self.native)
                    keys[idx] = (Uint64(uk) << Uint64(32)) | Uint64(~Uint32(idx))
                    add_hist(hist, uk >> Uint32(21))
                    i += 256
                row += blocks

        phase = segment_sync(state, Int32(0))
        publish(hist, state)
        if const_expr(self.first):  # noqa: SIM102
            if first < 32:
                m, s = raw_norm(raw_stats, tiles, mode)
                if lane == 0:
                    norms[0] = m
                    norms[1] = s

        ntiles, phase = select_topk(
            keys,
            winners,
            state,
            tile_count,
            tile_target,
            hist,
            aux,
            phase,
            2,
            values,
            winning_values,
            tiles,
        )

        self._expand_tiles(
            params[0],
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
        publish(hist, state)
        ntokens, phase = select_topk(
            keys,
            winners,
            state,
            tile_target * 128,
            target,
            hist,
            aux,
            Int32(1),
            2,
            values,
            winning_values,
            vocab,
        )
        i = first // 32
        while i < ntokens:
            key = Uint64(winners[i])
            rank = _winner_rank(winners, ntokens, i, winning_values, vocab)
            if (lane == 0) & (rank < target):
                # Apply the shared D0 normalization only after ranking. FP32
                # rounding can otherwise turn distinct logits into ties.
                if const_expr(self.first):
                    uk = Uint32(key >> Uint64(32))
                    z = Float32(
                        cutlass.select_(uk <= Uint32(1), Float32(-math.inf), decode(uk))
                    )
                    score = _score(z, norms[0], norms[1], cum[0], False)
                    key = raw_key(score, key)
                if params[11] != Int64(0):
                    keys[rank] = key
                else:
                    _write(output, rank, key, width, vocab)
            i += stride // 32
        if params[11] != Int64(0):
            phase = segment_sync(state, phase)
            if block == 0:
                counts = view(params[11] + Int64(g) * 8, Int64)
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
                    Int32(params[12] + offset),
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
        first = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        lane = first % 32
        stride = cute.arch.grid_dim()[0] * 256
        # Expand each chosen tile with one warp. Padding sorts below every
        # real token including -inf. The final tie breaker is the flat ID.
        reset_hist(hist)
        i = first // 32
        while i < ntiles:
            rank = i
            if ntiles != tile_target:
                rank = _winner_rank(winners, ntiles, i, winning_values, tiles)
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
                for k in cutlass.range_constexpr(4):
                    j = lane + k * 32
                    col = tile % tiles * 128 + j
                    dst = rank * 128 + j
                    if col < vocab:
                        z = Float32(logits[col])
                        if const_expr(self.first):
                            uk = sortable(z)
                        else:
                            uk = _score(z, m, s, prior, self.native)
                            values[dst] = sortable(z)
                        uk = max(uk, Uint32(1))
                        flat = row * vocab + col
                        keys[dst] = (Uint64(uk) << Uint64(32)) | Uint64(~Uint32(flat))
                        add_hist(hist, uk >> Uint32(21))
                    else:
                        keys[dst] = Uint64(0)
            i += stride // 32
