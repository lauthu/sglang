# SPDX-License-Identifier: Apache-2.0
"""SID-only score bounds and global parent ranking for dense D1 pruning."""

import math

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr

from sglang.kernels.ops.sampling.beam.common import BLOCK, WARPS_PER_CTA
from sglang.kernels.ops.sampling.beam.launch import add_rn, sub_rn
from sglang.kernels.ops.sampling.beam.online_lse import exp_fast, log_fast
from sglang.kernels.ops.sampling.beam.radix import sortable

RANK_THREADS = 128


@cute.jit
def hidden_vector(hidden, row, i):
    """Address a vector of eight BF16 values in the original or compact row."""
    addr = (hidden.iterator + Int64(row) * hidden.shape[1] + i * 8).toint()
    ptr = cute.make_ptr(Uint32, addr, cute.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(ptr, cute.make_layout(4))


@cute.jit
def _warp(x, add: cutlass.Constexpr):
    for i in cutlass.range_constexpr(5):
        peer = cute.arch.shuffle_sync_bfly(x, offset=16 >> i)
        if const_expr(add):
            x = add_rn(x, peer)
        else:
            x = cute.arch.fmax(x, peer)
    return x


@cute.jit
def _row_lane(row):
    # SM120 reduces offsets 0, 8, 32, 40 in lanes 0..3. SM90 uses
    # only the low bit. SM100 needs no correction.
    return ((row >> 3) & 1) | ((row >> 4) & 2)


class RankParents:
    def __init__(self, width, kept, codes):
        self.width = width
        self.kept = kept
        self.capacity = 1 << (width - 1).bit_length()
        # Pad the per-thread reduction tree, never the projected SID matrix.
        self.codes = codes
        self.levels = ((codes - 1) // BLOCK).bit_length()
        self.items = 1 << self.levels

    @cute.kernel
    def sid_bound(
        self,
        projected,
        sid,
        prefix,
        prior,
        ptr,
        children,
        hidden,
        upper,
        invalid,
        physical=None,
    ):
        row = cute.arch.block_idx()[0]
        t = cute.arch.thread_idx()[0]
        lane = t % 32
        warp = t // 32
        smem = cutlass.memory.SmemAllocator()
        layout = cute.make_layout(WARPS_PER_CTA)
        maxima = smem.allocate_tensor(Float32, layout, byte_alignment=16)
        sums = smem.allocate_tensor(Float32, layout, byte_alignment=16)
        legal = smem.allocate_tensor(Float32, layout, byte_alignment=16)
        p = Int32(prefix[row, 0])
        begin = ptr[p]
        end = ptr[p + 1]
        base = prior[row]
        source = row
        if const_expr(physical is not None):
            source = physical[row]

        # Adding the bias sets the sign bit of each BF16 magnitude above
        # 128, including NaN/Inf. The low half cannot carry into the high.
        v = cute.make_rmem_tensor(4, Uint32)
        flags = Uint32(0)
        for i in cutlass.range(t, hidden.shape[1] // 8, BLOCK, unroll_full=True):
            cute.autovec_copy(hidden_vector(hidden, row, i), v)
            for j in cutlass.range_constexpr(4):
                flags |= (Uint32(v[j]) & Uint32(0x7FFF7FFF)) + Uint32(0x3CFF3CFF)
        bad = ~(base <= Float32(0)) | ((flags & Uint32(0x80008000)) != Uint32(0))
        bad_warp = cute.arch.vote_ballot_sync(bad)
        if (lane == 0) & (bad_warp != 0):
            cute.arch.atomic_add(invalid.iterator, Int32(1), sem="relaxed", scope="gpu")

        # Use all SID logits in the denominator, including illegal children.
        x = cute.make_rmem_tensor(self.items, Float32)
        peak = Float32(-math.inf)
        for i in cutlass.range_constexpr(self.items):
            col = t + i * BLOCK
            x[i] = Float32(-math.inf)
            if col < self.codes:
                x[i] = Float32(projected[source, col])
                # Crop the padded BF16 band while reading it for the bound.
                # The CTA barrier below publishes the entire FP32 row before
                # the legal-child gather. Other paths already own FP32 logits.
                if const_expr(projected.element_type == cutlass.BFloat16):
                    sid[source, col] = x[i]
            peak = cute.arch.fmax(peak, x[i])
        peak = _warp(peak, False)
        if lane == 0:
            maxima[warp] = peak
        cute.arch.sync_threads()
        peak = Float32(-math.inf)
        if lane < WARPS_PER_CTA:
            peak = maxima[lane]
        m = _warp(peak, False)

        # Only the largest legal logit can contribute the numerator.
        z = Float32(-math.inf)
        for i in cutlass.range(t, end - begin, BLOCK):
            z = cute.arch.fmax(z, sid[source, children[begin + i]])
        z = _warp(z, False)
        if lane == 0:
            legal[warp] = z

        # Pairwise FP32 summation, at most five local, five warp and three CTA levels.
        for i in cutlass.range_constexpr(self.items):
            x[i] = exp_fast(sub_rn(x[i], m))
        for level in cutlass.range_constexpr(self.levels):
            d = self.items >> (level + 1)
            for i in cutlass.range_constexpr(d):
                x[i] = add_rn(x[i], x[i + d])
        subtotal = _warp(x[0], True)
        if lane == 0:
            sums[warp] = subtotal
        cute.arch.sync_threads()
        if warp == 0:
            subtotal = Float32(0)
            z = Float32(-math.inf)
            if lane < WARPS_PER_CTA:
                subtotal = sums[lane]
                z = legal[lane]
            s = _warp(subtotal, True)
            z = _warp(z, False)
            if lane == 0:
                # Inactive rows never win. Uncertain active bounds must
                # either receive a full projection or fail the strict cutoff.
                bound = Float32(math.inf)
                if (begin == end) | (base == Float32(-math.inf)):
                    bound = Float32(-math.inf)
                elif (
                    (base > Float32(-math.inf))
                    & (base < Float32(math.inf))
                    & (z >= Float32(-128))
                    & (z <= m)
                    & (m <= Float32(128))
                    & (s >= Float32(1))
                    & (s <= Float32(65536))
                ):
                    # Cover FP32 rounding in both the SID and full normalizers.
                    score = sub_rn(sub_rn(z, m), log_fast(s))
                    bound = add_rn(base, add_rn(score, Float32(1 / 128)))
                upper[row] = bound

    @cute.kernel
    def rank_and_gather(
        self, upper, hidden, compact, ids, cutoff, shifts, physical=None
    ):
        # Four warps per CTA. Each parent gets a unique global rank, even
        # on ties or when multiple inactive parents have a bound of -inf.
        t = cute.arch.thread_idx()[0]
        lane = t % 32
        row = cute.arch.block_idx()[0] * (RANK_THREADS // 32) + t // 32
        smem = cutlass.memory.SmemAllocator()
        keys = smem.allocate_tensor(
            Uint32, cute.make_layout(self.capacity), byte_alignment=16
        )
        for j in cutlass.range_constexpr(self.capacity // RANK_THREADS):
            i = t + j * RANK_THREADS
            key = Uint32(0)
            if i < self.width:
                key = sortable(upper[i])
                if key == Uint32(0x7FFFFFFF):  # -0 and +0 compare equal.
                    key = Uint32(0x80000000)
            keys[i] = key
        cute.arch.sync_threads()
        # A partial last CTA still participates in the shared-key load.
        if row < self.width:
            mine = Uint32(keys[row])
            n = Int32(0)
            for j in cutlass.range(self.capacity // 32, unroll=8):
                i = j * 32 + lane
                # Earlier rows win ties. Even key(-inf) > 0, so subtracting
                # one cannot underflow and padding never ranks ahead of a row.
                n += Int32(Uint32(keys[i]) > mine - Uint32(i < row))
            rank = cute.arch.warp_redux_sync(n, "add")
            if lane == 0:
                ids[rank] = row
                if rank == self.kept:
                    cutoff[0] = upper[row]
                # Each word encodes the original reduction lanes for one
                # quartet. Distinct ranks write distinct bytes on every replay.
                word = (rank >> 6) * 16 + ((rank >> 4) & 1) * 8 + (rank & 7)
                delta = cute.recast_tensor(shifts, Uint8)
                # Multi-group ranks are request-local, but the reference
                # projection uses the original leader-first physical row.
                original = row
                if const_expr(physical is not None):
                    original = physical[row]
                delta[4 * word + _row_lane(rank)] = Uint8(_row_lane(original ^ rank))
            if rank < self.kept:
                for i in cutlass.range(
                    lane, hidden.shape[1] // 8, 32, unroll_full=True
                ):
                    v = cute.make_rmem_tensor(4, Uint32)
                    cute.autovec_copy(hidden_vector(hidden, row, i), v)
                    cute.autovec_copy(v, hidden_vector(compact, rank, i))
