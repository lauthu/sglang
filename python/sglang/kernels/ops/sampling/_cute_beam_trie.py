# SPDX-License-Identifier: Apache-2.0
"""Single-launch CuTe DSL beam selection for the three trie levels.

Each request owns one row of the cooperative grid. The per-request scores,
prefixes and KV rows are independent allocations. Pass their addresses by
value so selection can consume the original projection without a pack kernel.
"""

import math

import cutlass
from cutlass import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
    cute,
)

from sglang.kernels.ops.sampling._cute_beam import (
    add_rn,
    group_arg,
    reduce_row,
    sub_rn,
    view,
)
from sglang.kernels.ops.sampling._cute_beam_radix import (
    BINS,
    BLOCK,
    STATE_SIZE,
    add_hist,
    decode,
    publish,
    reset_hist,
    segment_sync,
    select_topk,
    shfl_up_add_scan_i32,
    sortable,
    winner_rank,
)
from sglang.kernels.ops.sampling._cute_trie_norm import chunk_norm, merge_norm
from sglang.kernels.ops.sampling._single_beam import MAX_GROUPS
from sglang.kernels.ops.sampling._single_trie_norm import TRIE_CHUNK_SIZE

_DECODE_BASE = 28
_DECODE_STRIDE = 8
_ROOT_BASE = 15
_ROOT_STRIDE = 4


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
def _padding_slot(slots, start, degree, j):
    # Invert the rank of the j-th gap. slots[i] - i counts preceding gaps.
    lo = Int32(0)
    hi = degree
    while lo < hi:
        mid = (lo + hi) // 2
        if slots[start + mid] - mid <= j:
            lo = mid + 1
        else:
            hi = mid
    return lo + j


@cute.jit
def _raw_key(z, i):
    # Children are in physical slot order and a row has at most 8192.
    return (Uint64(sortable(z)) << Uint64(16)) | Uint64(65535 - i)


@cute.jit
def _local_cutoff(logits, row_start, children, start, degree, width, hist, aux):
    """Find a parent's raw-logit top-W cutoff before FP32 subtraction.

    A smaller logit can tie a larger one after normalization. At the local
    boundary that would admit a child the original per-row topk discarded.
    Use the last 256 bins for an 8-bit radix pass. Stop as soon as a prefix selects exactly W children.
    """
    t = cute.arch.thread_idx()[0]
    cutoff = Uint64(0)
    shift = Int32(40)
    need = width
    while shift >= 0:
        hist[BINS + t] = Int32(0)
        cute.arch.sync_threads()
        mask = ~Uint64(0) << Uint64(shift + 8)
        for i in cutlass.range(t, degree, BLOCK):
            key = _raw_key(logits[row_start + children[start + i]], i)
            if (key & mask) == cutoff:
                digit = Int32(key >> Uint64(shift)) & 255
                add_hist(hist, BINS + 255 - digit)
        cute.arch.sync_threads()

        count = hist[BINS + t]
        inclusive = shfl_up_add_scan_i32(count)
        if t % 32 == 31:
            aux[t // 32] = inclusive
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(8):
            if t // 32 > j:
                inclusive += aux[j]
        before = inclusive - count
        if (before < need) & (need <= inclusive):
            aux[8] = 255 - t
            aux[9] = need - before
            aux[10] = count
        cute.arch.sync_threads()
        cutoff = cutoff | (Uint64(aux[8]) << Uint64(shift))
        need = aux[9]
        shift = Int32(cutlass.select_(need == aux[10], -1, shift - 8))
    return cutoff


@cute.jit
def _normalize_projection(
    addr, scratch, vocab, width, leader, tail, warp, state, pack: cutlass.Constexpr
):
    """Reduce all 8K chunks, then fold them in the original vocabulary order.

    Chunks are independent across CTAs. Chunk-major scratch lets adjacent
    threads merge adjacent rows. The first barrier also publishes cleared
    per-request state and the first chunk doubles as the final output.
    """
    t = cute.arch.thread_idx()[0]
    bx = cute.arch.block_idx()[0]
    blocks = cute.arch.grid_dim()[0]
    chunks = (vocab - 1) // TRIE_CHUNK_SIZE + 1
    for i in cutlass.range(bx, width * chunks, blocks):
        row = i // chunks
        piece = i - row * chunks
        src = Int32(cutlass.select_(row == 0, leader, tail + row - 1))
        start = piece * TRIE_CHUNK_SIZE
        data = view(addr + (Int64(src) * Int64(vocab) + Int64(start)) * 2, BFloat16)
        mx, lse = chunk_norm(data, min(TRIE_CHUNK_SIZE, vocab - start), warp, pack)
        if t == 0:
            at = (piece * width + row) * 2
            scratch[at] = mx
            scratch[at + 1] = lse
    phase = segment_sync(state, Int32(0))
    for row in cutlass.range(bx * BLOCK + t, width, blocks * BLOCK):
        mx = Float32(scratch[row * 2])
        lse = Float32(scratch[row * 2 + 1])
        for k in cutlass.range(1, chunks, unroll=3):
            at = (k * width + row) * 2
            mx, lse = merge_norm(mx, lse, scratch[at], scratch[at + 1])
        scratch[row * 2] = mx
        scratch[row * 2 + 1] = lse
    return segment_sync(state, phase)


class TrieDecode:
    """D1 always remaps one KV slot. Final D2 uses dense or CSR children."""

    NUM_PARAMS = _DECODE_BASE + _DECODE_STRIDE * MAX_GROUPS

    def __init__(
        self, final: bool, sparse: bool, truncate: bool = False, pack: int = 0
    ):
        self.pack = pack
        self.final = final
        self.sparse = sparse
        self.truncate = truncate

    @cute.kernel
    def single_trie_kernel(self, params: tuple):
        t = cute.arch.thread_idx()[0]
        bx, group, _ = cute.arch.block_idx()
        blocks = cute.arch.grid_dim()[0]
        first = bx * BLOCK + t
        stride = blocks * BLOCK

        logits = view(params[0], Float32)
        stats = view(params[1], Float32)
        ptr = view(params[2], Int32)
        children = view(params[3], Int32)
        slots = view(params[4], Int32)
        index = view(params[5], Int32)
        mask = view(params[6], Uint8)
        table = view(params[7], Int32)
        tokens = view(params[8], Int64)
        parents = view(params[9], Int64)
        scores = view(params[10], Float32)
        out_prefix = view(params[11], Int64)
        old_kv = view(params[12], Int32)
        new_kv = view(params[13], Int32)
        pitch = params[18]
        c = Int32(params[19])
        row_stride = Int32(params[20])
        key_stride = Int32(params[21])
        token_start = Int32(params[22])
        mode = Int32(params[23])
        columns = Int32(params[24])

        prefix = view(group_arg(params, _DECODE_BASE, _DECODE_STRIDE, group), Int64)
        cum = view(group_arg(params, _DECODE_BASE + 1, _DECODE_STRIDE, group), Float32)
        kv_rows = view(
            group_arg(params, _DECODE_BASE + 2, _DECODE_STRIDE, group), Int64
        )
        width = Int32(group_arg(params, _DECODE_BASE + 3, _DECODE_STRIDE, group))
        leader = Int32(group_arg(params, _DECODE_BASE + 4, _DECODE_STRIDE, group))
        tail = Int32(group_arg(params, _DECODE_BASE + 5, _DECODE_STRIDE, group))
        kv_start = group_arg(params, _DECODE_BASE + 6, _DECODE_STRIDE, group)
        offset = Int32(group_arg(params, _DECODE_BASE + 7, _DECODE_STRIDE, group))
        state = view(params[14] + Int64(group * STATE_SIZE * 4), Int32)
        winners = view(params[15] + Int64(group * BINS * 8), Uint64)
        keys = view(params[16] + Int64(offset * key_stride) * Int64(8), Uint64)
        codes = view(params[17] + Int64(offset * row_stride) * Int64(4), Int32)

        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(
            Int32, cute.make_layout(BINS + BLOCK), byte_alignment=16
        )
        warp = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=8)
        aux = smem.allocate_tensor(Int32, cute.make_layout(11), byte_alignment=4)
        base = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)

        raw = None
        raw_winners = None
        if const_expr(self.pack > 0):
            raw = view(params[25] + Int64(offset * key_stride) * 4, Uint32)
            raw_winners = view(params[26] + Int64(group * BINS * 4), Uint32)

        # Reset private state inside the launch so graph replay needs no memset.
        neg = sortable(Float32(-math.inf))
        lower = min(width, min(c, row_stride))
        for i in cutlass.range(first, STATE_SIZE, stride):
            state[i] = Int32(0)
        reset_hist(hist)
        if const_expr(self.pack > 0):
            chunks = (columns - 1) // TRIE_CHUNK_SIZE + 1
            norms = view(params[27] + Int64(offset * chunks) * 8, Float32)
            phase = _normalize_projection(
                params[1], norms, columns, width, leader, tail, warp, state, self.pack
            )
        else:
            phase = segment_sync(state, Int32(0))
        for row in cutlass.range(bx, width, blocks):
            src = Int32(cutlass.select_(row == 0, leader, tail + row - 1))
            parent = _parent(prefix, row, c, index, self.final, self.sparse)
            start = ptr[parent]
            degree = ptr[parent + 1] - start
            # Only the first ceil(width / lower) rows need masked slots.
            # All later padding loses to these keys on (score, -flat).
            count = Int32(
                cutlass.select_(row * lower < width, max(degree, lower), degree)
            )
            prior = cum[row]
            if t == 0:
                base[0] = cute.arch.atomic_add(
                    state.iterator, count, sem="relaxed", scope="gpu"
                )
                if const_expr(not self.final):
                    old_kv[offset + row] = table[kv_rows[row] * pitch + kv_start]
            if const_expr(self.pack > 0):
                mx, lse = norms[row * 2], norms[row * 2 + 1]
                cute.arch.sync_threads()
            else:
                mx, lse = reduce_row(stats, src * columns, warp, mode, columns)
            pos = base[0]
            cutoff = Uint64(0)
            if const_expr(self.truncate):  # noqa: SIM102
                if (degree > width) & (prior != Float32(-math.inf)):
                    cutoff = _local_cutoff(
                        logits, src * c, children, start, degree, width, hist, aux
                    )
            for i in cutlass.range(t, count, BLOCK):
                key = neg
                raw_value = neg
                slot = Int32(0)
                code = Int32(0)
                if i < degree:
                    code = children[start + i]
                    if const_expr(self.sparse and self.pack == 0):
                        slot = slots[start + i]
                    else:
                        slot = code
                    z = logits[src * c + code]
                    raw_value = sortable(z)
                    if (prior != Float32(-math.inf)) & (z != Float32(-math.inf)):
                        key = sortable(add_rn(prior, sub_rn(sub_rn(z, mx), lse)))
                        if const_expr(self.truncate):  # noqa: SIM102
                            if _raw_key(z, i) < cutoff:
                                key = neg
                                raw_value = neg
                    if const_expr(self.sparse and self.pack == 0):
                        code = Int32(
                            cutlass.select_(
                                z == Float32(-math.inf), children[start], code
                            )
                        )
                else:
                    if const_expr(self.sparse and self.pack == 0):
                        slot = _padding_slot(slots, start, degree, i - degree)
                        if degree > 0:
                            code = children[start]
                    else:
                        slot = _padding_slot(children, start, degree, i - degree)
                flat = row * row_stride + slot
                if const_expr(self.sparse and self.pack == 0):
                    codes[flat] = code
                keys[pos + i] = _pack(key, flat)
                if const_expr(self.pack > 0):
                    raw[pos + i] = raw_value
                add_hist(hist, Int32(key >> Uint32(21)))
            cute.arch.sync_threads()
        publish(hist, state)
        kept, phase = select_topk(
            keys,
            winners,
            state,
            Int32(-1),
            width,
            hist,
            aux,
            phase,
            2,
            raw,
            raw_winners,
            row_stride,
        )
        # Within a parent the original local top-k precedes normalization.
        # Preserve that order even if distinct logits round to the same score.
        for i in cutlass.range(first // 32, kept, stride // 32):
            winner = Uint64(winners[i])
            key = Uint32(winner >> Uint64(32))
            flat = Int32(~Uint32(winner))
            rank = winner_rank(winners, kept, i, raw_winners, row_stride)
            if (t % 32 == 0) & (rank < width):
                row = flat // row_stride
                dest = offset + rank
                if const_expr(self.pack > 0):
                    # The original dense and sparse masks both scatter
                    # children into a C-wide row before top-k. Keep the
                    # code in the key, including when C exceeds CSR stride.
                    code = flat % c
                    if raw_winners[i] == neg:
                        parent = _parent(prefix, row, c, index, self.final, self.sparse)
                        start = ptr[parent]
                        code = Int32(0)
                        if start < ptr[parent + 1]:
                            code = children[start]
                elif const_expr(self.sparse):
                    code = codes[flat]
                else:
                    code = flat % row_stride
                    if key == neg:
                        parent = _parent(prefix, row, c, index, self.final, self.sparse)
                        if (cum[row] != Float32(-math.inf)) | (
                            mask[parent * c + code] == Uint8(0)
                        ):
                            start = ptr[parent]
                            code = Int32(0)
                            if start < ptr[parent + 1]:
                                code = children[start]
                tokens[dest] = Int64(token_start + code)
                parents[dest] = Int64(row)
                scores[dest] = decode(key)
                if const_expr(not self.final):
                    out_prefix[2 * dest] = prefix[row]
                    out_prefix[2 * dest + 1] = Int64(code)
                    kv = old_kv[offset + row]
                    new_kv[dest] = kv
                    table[kv_rows[rank] * pitch + kv_start] = kv


@cute.jit
def _max(a, b):
    return Float32(cutlass.select_(cute.math.isnan(b) | (b > a), b, a))


@cute.jit
def _warp_max(m):
    for j in cutlass.range_constexpr(5):
        m = _max(m, cute.arch.shuffle_sync_down(m, offset=16 >> j))
    return m


@cute.jit
def _block_max(x, warp):
    t = cute.arch.thread_idx()[0]
    m = _warp_max(x)
    if t % 32 == 0:
        warp[t // 32] = m
    cute.arch.sync_threads()
    if t < 32:
        v = Float32(-math.inf)
        if t < 8:
            v = warp[t]
        v = _warp_max(v)
        if t == 0:
            warp[0] = v
    cute.arch.sync_threads()
    return warp[0]


@cute.jit
def _block_sum(x, scratch):
    # ATen reduces by descending offsets. Only thread zero consumes the sum.
    t = cute.arch.thread_idx()[0]
    for j in cutlass.range_constexpr(3):
        step = 128 >> j
        if (t >= step) & (t < 2 * step):
            scratch[t] = x
        cute.arch.sync_threads()
        if t < step:
            x = add_rn(x, scratch[t + step])
    if t < 32:
        for j in cutlass.range_constexpr(5):
            x = add_rn(x, cute.arch.shuffle_sync_down(x, offset=16 >> j))
    return x


@cute.jit
def _partial(row, n, shift, lane, stride):
    # The ATen exp buffer is aligned even if the source row is unaligned.
    # Four independent sums reproduce its float4 accumulators exactly.
    acc = cute.make_rmem_tensor(4, Float32)
    acc.fill(Float32(0))
    for i in cutlass.range(lane, n // 4, stride):
        for j in cutlass.range_constexpr(4):
            z = sub_rn(row[4 * i + j], shift)
            acc[j] = add_rn(acc[j], cute.math.exp(z, fastmath=False))
    if lane < n % 4:
        z = sub_rn(row[n - n % 4 + lane], shift)
        acc[0] = add_rn(acc[0], cute.math.exp(z, fastmath=False))
    return add_rn(add_rn(add_rn(acc[0], acc[1]), acc[2]), acc[3])


@cute.jit
def _write_root(tokens, parents, scores, prefix, start, dest, code, score):
    tokens[dest] = Int64(start + code)
    parents[dest] = Int64(0)
    scores[dest] = score
    if prefix != Int64(0):
        view(prefix, Int64)[dest] = Int64(code)


class TriePrefill:
    """D0 ranks raw logits, then subtracts the full-vocabulary normalizer."""

    NUM_PARAMS = _ROOT_BASE + _ROOT_STRIDE * MAX_GROUPS

    @cute.kernel
    def single_trie_prefill_kernel(self, params: tuple):
        t = cute.arch.thread_idx()[0]
        bx, group, _ = cute.arch.block_idx()
        blocks = cute.arch.grid_dim()[0]
        first = bx * BLOCK + t
        stride = blocks * BLOCK
        cum = view(group_arg(params, _ROOT_BASE, _ROOT_STRIDE, group), Float32)
        leader = Int32(group_arg(params, _ROOT_BASE + 1, _ROOT_STRIDE, group))
        width = Int32(group_arg(params, _ROOT_BASE + 2, _ROOT_STRIDE, group))
        offset = Int32(group_arg(params, _ROOT_BASE + 3, _ROOT_STRIDE, group))
        columns = Int32(params[11])
        c = Int32(params[12])
        valid = Int32(params[13])
        token_start = Int32(params[14])
        row = view(params[0] + Int64(leader * columns) * Int64(4), Float32)
        children = view(params[1], Int32)
        mask = view(params[2], Uint8)
        tokens = view(params[3], Int64)
        parents = view(params[4], Int64)
        scores = view(params[5], Float32)
        prefix = params[6]
        state = view(params[7] + Int64(group * STATE_SIZE * 4), Int32)
        winners = view(params[8] + Int64(group * BINS * 8), Uint64)
        keys = view(params[9] + Int64(group * c * 8), Uint64)
        partial = view(params[10] + Int64(group * 2 * BLOCK * 4), Float32)

        smem = cutlass.memory.SmemAllocator()
        order = smem.allocate_tensor(Uint64, cute.make_layout(BINS), byte_alignment=16)
        hist = cute.recast_tensor(order, Int32)
        warp = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=8)
        scratch = smem.allocate_tensor(
            Float32, cute.make_layout(BLOCK), byte_alignment=4
        )
        aux = smem.allocate_tensor(Int32, cute.make_layout(11), byte_alignment=4)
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
        for i in cutlass.range(first, columns, stride):
            m = _max(m, row[i])
        m = _block_max(m, warp)
        if t == 0:
            partial[bx] = m
            best[0] = Int32(-1)
        phase = segment_sync(state, Int32(0))
        m = Float32(-math.inf)
        if t < blocks:
            m = partial[t]
        shift = _block_max(m, warp)
        if (shift == Float32(math.inf)) | (shift == Float32(-math.inf)):
            shift = Float32(0)

        # ATen uses 512 logical threads. Emulate its first reduction step
        # with two independent lanes per thread of our 256-thread CTA.
        parts = Int32(1)
        if columns > 255 * 512:
            parts = (columns + 8191) // 8192
        if bx < parts:
            lane = bx * 512 + t
            a = _partial(row, columns, shift, lane, parts * 512)
            b = _partial(row, columns, shift, lane + BLOCK, parts * 512)
            value = _block_sum(add_rn(a, b), scratch)
            if t == 0:
                partial[BLOCK + bx] = value
        kept = n
        if n > BINS:
            publish(hist, state)
            kept, phase = select_topk(
                keys, winners, state, n, target, hist, aux, phase, min_pass=1
            )
        else:
            phase = segment_sync(state, phase)
        piece = Float32(0)
        if t < parts:
            piece = partial[BLOCK + t]
        total = _block_sum(piece, scratch)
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
