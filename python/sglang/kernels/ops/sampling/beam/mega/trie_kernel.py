# SPDX-License-Identifier: Apache-2.0
"""Trie prefill and the per-parent and per-winner operations for decode."""

import math

import cutlass
from cutlass import (
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
    cute,
)

from sglang.kernels.ops.sampling.beam.common import (
    BLOCK,
)
from sglang.kernels.ops.sampling.beam.launch import (
    BeamSmem,
    add_rn,
    group_arg,
    sub_rn,
    view,
)
from sglang.kernels.ops.sampling.beam.mega.layout import TrieDecodeArgs as Decode
from sglang.kernels.ops.sampling.beam.mega.layout import TriePrefillArgs as Prefill
from sglang.kernels.ops.sampling.beam.online_lse import block_reduce, reduce_row
from sglang.kernels.ops.sampling.beam.radix import (
    AUX_SIZE,
    BINS,
    STATE_SIZE,
    add_hist,
    decode,
    reset_hist,
    segment_sync,
    select_topk,
    sortable,
    winner_rank,
)


@cute.jit
def _pack(key, slot):
    return (Uint64(key) << Uint64(32)) | Uint64(Uint32(0xFFFFFFFF) - Uint32(slot))


@cute.jit
def _rank(winners, kept, width, order, limit: cutlass.Constexpr):
    """Rank 32 packed keys per block, using eight lanes per key."""
    t = cute.arch.thread_idx()[0]
    bx = cute.arch.block_idx()[0]
    dest = Int32(-1)
    mine = Uint64(0)
    if bx * 32 < kept:
        for j in cutlass.range_constexpr(limit // BLOCK):
            i = t + j * BLOCK
            v = Uint64(0)
            if i < kept:
                v = Uint64(winners[i])
            order[i] = v
        cute.arch.sync_threads()
        item = bx * 32 + t // 8
        mine = Uint64(order[item])
        rank = Int32(0)
        for j in cutlass.range(limit // 8, unroll=4):
            rank = rank + Int32(Uint64(order[8 * j + t % 8]) > mine)
        for d in cutlass.range_constexpr(3):
            rank = rank + cute.arch.shuffle_sync_bfly(rank, offset=1 << d)
        if (t % 8 == 0) & (item < kept) & (rank < width):
            dest = rank
    return dest, Uint32(mine >> Uint64(32)), Int32(Uint32(0xFFFFFFFF) - Uint32(mine))


@cute.jit
def _parent(prefix, row, c, index, final: cutlass.Constexpr, sparse: cutlass.Constexpr):
    if const_expr(not final):
        parent = Int32(prefix[row])
    else:
        parent = Int32(prefix[2 * row]) * c + Int32(prefix[2 * row + 1])
        if const_expr(sparse):
            # Each pair stores the rank at the start of a 32-prefix word
            # and the bitmap for that word. Missing AB maps to row zero.
            word = 2 * (parent >> 5)
            bits = Uint32(index[word + 1])
            bit = Uint32(1) << Uint32(parent & 31)
            parent = Int32(0)
            if (bits & bit) != Uint32(0):
                before = cute.arch.popc(bits & (bit - Uint32(1)))
                parent = index[word] + Int32(before) + 1
    return parent


@cute.jit
def _padding_code(children, start, degree, j):
    # Invert the rank of the j-th gap. children[start + i] - i counts preceding gaps.
    lo = Int32(0)
    hi = degree
    while lo < hi:
        mid = (lo + hi) // 2
        if children[start + mid] - mid <= j:
            lo = mid + 1
        else:
            hi = mid
    return lo + j


@cute.jit
def _decode_views(params, group):
    """Resolve inline or indirect request metadata. All scratch offsets are per request."""
    logits = view(params[Decode.LOGITS], Float32)
    # Load a whole K1 (max, sum) pair at once for descriptor-backed teams.
    # Inline batches retain their scalar loads and register budget.
    stats_dtype = Float32 if const_expr(len(params) == Decode.COUNT) else Int64
    stats = view(params[Decode.STATS], stats_dtype)
    ptr = view(params[Decode.PTR], Int32)
    children = view(params[Decode.CHILDREN], Int32)
    index = view(params[Decode.RANK], Int32)
    table = view(params[Decode.REQ_TO_TOKEN], Int32)
    tokens = view(params[Decode.TOKENS], Int64)
    parents = view(params[Decode.PARENTS], Int64)
    scores = view(params[Decode.SCORES], Float32)
    out_prefix = view(params[Decode.OUT_PREFIX], Int64)
    old_kv = view(params[Decode.OLD_KV], Int32)
    new_kv = view(params[Decode.NEW_KV], Int32)
    pitch = params[Decode.KV_PITCH]
    c = Int32(params[Decode.CODEBOOK_SIZE])
    key_stride = Int32(params[Decode.KEY_STRIDE])
    token_start = Int32(params[Decode.TOKEN_START])
    tiles_per_row = Int32(params[Decode.TILES_PER_ROW])

    prefix = view(group_arg(params, Decode.PREFIX, Decode.STRIDE, group), Int64)
    cum = view(group_arg(params, Decode.PRIOR, Decode.STRIDE, group), Float32)
    kv_rows = view(group_arg(params, Decode.KV_ROWS, Decode.STRIDE, group), Int64)
    width = Int32(group_arg(params, Decode.WIDTH, Decode.STRIDE, group))
    leader = Int32(group_arg(params, Decode.LEADER, Decode.STRIDE, group))
    tail = Int32(group_arg(params, Decode.TAIL, Decode.STRIDE, group))
    kv_start = group_arg(params, Decode.KV_START, Decode.STRIDE, group)
    offset = Int32(group_arg(params, Decode.OFFSET, Decode.STRIDE, group))
    # Inline records have small compile-time bounds. Only device tables
    # can span more than 2 GiB of per-request scratch.
    slot = group if const_expr(len(params) == Decode.COUNT) else Int64(group)
    state = view(params[Decode.STATE] + Int64(slot * STATE_SIZE * 4), Int32)
    winners = view(params[Decode.WINNERS] + Int64(slot * BINS * 8), Uint64)
    keys = view(params[Decode.KEYS] + Int64(offset) * Int64(key_stride) * 8, Uint64)
    raw = view(params[Decode.RAW] + Int64(offset) * Int64(key_stride) * 4, Uint32)
    raw_winners = view(params[Decode.RAW_WINNERS] + Int64(slot * BINS * 4), Uint32)

    request = (prefix, cum, width, leader, tail, offset)
    trie = (c, index, ptr, children)
    projection = (stats, tiles_per_row, logits)
    kv = (table, kv_rows, pitch, kv_start, old_kv, new_kv)
    output = (tokens, token_start, parents, scores, out_prefix)
    buffers = (state, winners, keys, raw, raw_winners)
    return request, trie, projection, kv, output, buffers


@cute.jit
def _score_parent(
    row,
    request,
    trie,
    projection,
    kv,
    buffers,
    shared,
    lower,
    neg,
    final: cutlass.Constexpr,
    sparse: cutlass.Constexpr,
):
    """A whole CTA owns each row. Snapshot D1 KV before any winner can overwrite it."""
    prefix, cum, width, leader, tail, offset = request
    c, index, ptr, children = trie
    table, kv_rows, pitch, kv_start, old_kv, _ = kv
    stats, tiles_per_row, logits = projection
    state, _, keys, raw, _ = buffers
    warp, base, hist = shared
    t = cute.arch.thread_idx()[0]
    src = Int32(cutlass.select_(row == 0, leader, tail + row - 1))
    parent = _parent(prefix, row, c, index, final, sparse)
    start = ptr[parent]
    degree = ptr[parent + 1] - start
    # Only the first ceil(width / lower) rows need masked slots.
    # All later padding loses to these keys on (score, -flat).
    count = Int32(cutlass.select_(row * lower < width, max(degree, lower), degree))
    prior = cum[row]
    if t == 0:
        base[0] = cute.arch.atomic_add(
            state.iterator, count, sem="relaxed", scope="gpu"
        )
        if const_expr(not final):
            old_kv[offset + row] = table[kv_rows[row] * pitch + kv_start]
    stats_offset = Int64(src) * Int64(tiles_per_row)
    pairs = view(stats.iterator.toint() + stats_offset * 8, stats.element_type)
    mx, lse = reduce_row(pairs, Int32(0), warp, tiles_per_row)
    pos = base[0]
    # The global cutoff and winner_rank break rounded ties by raw logit and code.
    for i in cutlass.range(t, count, BLOCK):
        key = neg
        raw_value = neg
        code = Int32(0)
        if i < degree:
            code = children[start + i]
            z = logits[src * c + code]
            raw_value = sortable(z)
            if (prior != Float32(-math.inf)) & (z != Float32(-math.inf)):
                key = sortable(add_rn(prior, sub_rn(sub_rn(z, mx), lse)))
        else:
            code = _padding_code(children, start, degree, i - degree)
        # Both the dense and CSR references rank a C-wide masked row.
        # Keep the code in the key even when CSR has very few children.
        keys[pos + i] = _pack(key, row * c + code)
        raw[pos + i] = raw_value
        add_hist(hist, Int32(key >> Uint32(21)))
    cute.arch.sync_threads()


@cute.jit
def _emit_winner(
    i,
    kept,
    request,
    trie,
    kv,
    output,
    buffers,
    neg,
    final: cutlass.Constexpr,
    sparse: cutlass.Constexpr,
):
    """Run only after all winner pairs and source KV snapshots are visible."""
    prefix, _, width, _, _, offset = request
    c, index, ptr, children = trie
    table, kv_rows, pitch, kv_start, old_kv, new_kv = kv
    tokens, token_start, parents, scores, out_prefix = output
    _, winners, _, _, raw_winners = buffers
    t = cute.arch.thread_idx()[0]
    winner = Uint64(winners[i])
    key = Uint32(winner >> Uint64(32))
    flat = Int32(~Uint32(winner))
    rank = winner_rank(winners, kept, i, raw_winners, c)
    if (t % 32 == 0) & (rank < width):
        row = flat // c
        dest = offset + rank
        code = flat % c
        if raw_winners[i] == neg:
            parent = _parent(prefix, row, c, index, final, sparse)
            start = ptr[parent]
            code = Int32(0)
            if start < ptr[parent + 1]:
                code = children[start]
        tokens[dest] = Int64(token_start + code)
        parents[dest] = Int64(row)
        scores[dest] = decode(key)
        if const_expr(not final):
            out_prefix[2 * dest] = prefix[row]
            out_prefix[2 * dest + 1] = Int64(code)
            slot = old_kv[offset + row]
            new_kv[dest] = slot
            table[kv_rows[rank] * pitch + kv_start] = slot


@cute.jit
def _write_root(tokens, parents, scores, prefix, start, dest, code, score):
    tokens[dest] = Int64(start + code)
    parents[dest] = Int64(0)
    scores[dest] = score
    if prefix != Int64(0):
        view(prefix, Int64)[dest] = Int64(code)


class TriePrefill:
    """D0 ranks raw logits, then subtracts the full-vocabulary normalizer."""

    @cute.kernel
    def mega_beam_trie_prefill_kernel(self, params: tuple):
        t = cute.arch.thread_idx()[0]
        bx, group, _ = cute.arch.block_idx()
        blocks = cute.arch.grid_dim()[0]
        first = bx * BLOCK + t
        stride = blocks * BLOCK
        cum = view(group_arg(params, Prefill.PRIOR, Prefill.STRIDE, group), Float32)
        leader = Int32(group_arg(params, Prefill.LEADER, Prefill.STRIDE, group))
        width = Int32(group_arg(params, Prefill.WIDTH, Prefill.STRIDE, group))
        offset = Int32(group_arg(params, Prefill.OFFSET, Prefill.STRIDE, group))
        vocab_size = Int32(params[Prefill.VOCAB_SIZE])
        c = Int32(params[Prefill.CODEBOOK_SIZE])
        valid = Int32(params[Prefill.MAX_DEGREE])
        token_start = Int32(params[Prefill.TOKEN_START])
        row = view(
            params[Prefill.LOGITS] + Int64(leader) * Int64(vocab_size) * 4, Float32
        )
        children = view(params[Prefill.CHILDREN], Int32)
        mask = view(params[Prefill.MASK], Uint8)
        tokens = view(params[Prefill.TOKENS], Int64)
        parents = view(params[Prefill.PARENTS], Int64)
        scores = view(params[Prefill.SCORES], Float32)
        prefix = params[Prefill.OUT_PREFIX]
        state = view(params[Prefill.STATE] + Int64(group) * (STATE_SIZE * 4), Int32)
        winners = view(params[Prefill.WINNERS] + Int64(group) * (BINS * 8), Uint64)
        keys = view(params[Prefill.KEYS] + Int64(group) * (c * 8), Uint64)
        partial = view(
            params[Prefill.PARTIAL] + Int64(group) * (2 * BLOCK * 4), Float32
        )

        smem = BeamSmem()
        order = smem.allocate_tensor(Uint64, cute.make_layout(BINS), byte_alignment=16)
        hist = cute.recast_tensor(order, Int32)
        warp = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=8)
        aux = smem.allocate_tensor(Int32, cute.make_layout(AUX_SIZE), byte_alignment=4)
        best = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)

        target = min(width, c)
        n = max(target, valid)
        neg = sortable(Float32(-math.inf))
        if n > BINS:
            for i in cutlass.range(first, STATE_SIZE, stride):
                state[i] = Int32(0)
            reset_hist(hist)
        elif first == 0:
            state[STATE_SIZE - 1] = Int32(0)
        for i in cutlass.range(first, n, stride):
            code = children[i]
            key = neg
            if i < valid:
                key = sortable(row[token_start + code])
            packed = _pack(key, code)
            if n <= BINS:
                winners[i] = packed
            else:
                keys[i] = packed
                add_hist(hist, Int32(key >> Uint32(21)))

        # Reuse the initialization and first radix barriers to publish the
        # full-vocabulary maximum, then the per-block exp sums.
        m = Float32(-math.inf)
        for i in cutlass.range(first, vocab_size, stride):
            m = cute.arch.fmax(m, row[i], nan=True)
        m = block_reduce(m, warp, False)
        if t == 0:
            partial[bx] = m
            best[0] = Int32(-1)
        phase = segment_sync(state, Int32(0))
        m = Float32(-math.inf)
        if t < blocks:
            m = partial[t]
        shift = block_reduce(m, warp, False)
        if (shift == Float32(math.inf)) | (shift == Float32(-math.inf)):
            shift = Float32(0)

        subtotal = Float32(0)
        for i in cutlass.range(first, vocab_size, stride):
            subtotal += cute.math.exp(row[i] - shift, fastmath=False)
        subtotal = block_reduce(subtotal, warp, True)
        if t == 0:
            partial[BLOCK + bx] = subtotal
        kept = n
        if n > BINS:
            kept, phase = select_topk(
                (state, winners, keys), (hist, aux), n, target, phase, min_pass=1
            )
        else:
            phase = segment_sync(state, phase)
        piece = Float32(0)
        if t < blocks:
            piece = partial[BLOCK + t]
        total = block_reduce(piece, warp, True)
        if t == 0:
            warp[0] = add_rn(cute.math.log(total, fastmath=False), shift)
        cute.arch.sync_threads()
        lse = warp[0]
        rank = Int32(-1)
        key = neg
        slot = Int32(0)
        if kept <= 256:
            rank, key, slot = _rank(winners, kept, target, order, 256)
        else:
            rank, key, slot = _rank(winners, kept, target, order, BINS)
        if rank >= 0:
            prior = cum[0]
            score = Float32(-math.inf)
            if (prior != Float32(-math.inf)) & (key != neg):
                score = add_rn(prior, sub_rn(decode(key), lse))
            # A dead parent retains its legal child, while a padding slot
            # uses the first child. Keep the exact mask fallback on -inf.
            code = slot
            if (key == neg) & (
                (prior != Float32(-math.inf)) | (mask[slot] == Uint8(0))
            ):
                code = children[0]
            _write_root(
                tokens, parents, scores, prefix, token_start, offset + rank, code, score
            )
            if rank == 0:
                best[0] = code
        if target < width:
            # Only the block containing rank zero needs to pad W > C.
            cute.arch.sync_threads()
            if best[0] >= 0:
                for i in cutlass.range(target + t, width, BLOCK):
                    _write_root(
                        tokens,
                        parents,
                        scores,
                        prefix,
                        token_start,
                        offset + i,
                        best[0],
                        Float32(-math.inf),
                    )
