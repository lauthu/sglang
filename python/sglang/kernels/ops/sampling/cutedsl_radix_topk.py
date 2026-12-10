# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Multi-group ragged 2048-bin radix top-k in CuTe-DSL (`sampling.cutedsl_radix_topk`).

Why this primitive exists instead of calling an off-the-shelf top-k library:
1. `quack.topk` uses single-row bitonic sort and asserts `k <= 128` and `N <= 4096`
   (power-of-two only), which cannot cover beam widths `W = 256..2048` or candidate
   spaces `N = 65,536..16,384,000`.
2. CCCL `cub::DeviceTopK` / `cub::DeviceBatchedTopK` (through CUDA 13.3) static-asserts
   `determinism::not_guaranteed` + `output_ordering::unsorted`, whereas beam search
   requires sorted outputs (for `joint_select` stop-token rank cutoffs and ranked beam
   results).
3. `flashinfer.top_k` / `flashinfer.topk_varlen`:
   - `flashinfer.top_k` takes only rectangular `[B, D]` with a single scalar `k`
     (cannot batch ragged `(N_g, k_g)` groups in one launch), rejects `N = 16.38M,
     k = 2000` (`invalid configuration argument`), and its native multi-CTA radix
     path uses inter-CTA spin barriers that deadlock when CTA count exceeds single-wave
     SM residency on SM120;
   - `flashinfer.topk_varlen` (`radix` CuTe-DSL) targets SM100+ only (no Hopper SM90),
     returns unsorted outputs, and uses the same inter-CTA spin barrier;
   - neither can fuse the first 11-bit histogram pass (`Hist1`) or per-tile upper-bound
     summaries (`mFlatTileMax`) into the upstream candidate-scoring kernel, which would
     force an extra full global write + read of `[G, N_max]` candidates.

Architecture (non-blocking, deadlock-free across SM90, SM100, and SM120):
- Uses non-blocking `atom.global.acq_rel.gpu.add.s32` last-arriver tickets across
  independent kernel launches (`Hist1` fused in producer -> `_RadixHist2Kernel` ->
  `_RadixCollectKernel` -> `_RadixFinalizeKernel`), so arbitrary `N` (including
  `16.38M+` on LHA) executes safely across any number of waves with zero spin-wait
  deadlock risk.
- All global histograms, counters, and optional `mFlatTileMax` tile summaries self-reset
  inside the consuming/last-arriving CTA, requiring zero `cudaMemset` under CUDA Graph
  capture and multi-replay.
- Returns descending-sorted packed `int64` keys `(ukey, payload)` per group. Both the
  `<= 256` 22-bit threshold bucket fast path and the `> 256` 10-bit bucket overflow slow
  path break ties deterministically by lowest `payload` (lowest candidate index / `(row,
  token)` pair) without multi-pass global index histograms.
"""

from __future__ import annotations

import functools
from typing import Optional, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from quack.compile_utils import make_fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map

RADIX_HIST_BINS = 2048
RADIX_FLAT_TILE_SIZE = 4096
RADIX_BUCKET_CAP = 256
RADIX_RANK_SLICE = 32

# Ragged group descriptor `mRadixDesc [G, RADIX_DESC_COLS]` int64 layout.
RADIX_DESC_CAND_BASE = 0
RADIX_DESC_TOTAL_LEN = 1
RADIX_DESC_TARGET_K = 2
RADIX_DESC_OUT_BASE = 3
RADIX_DESC_FMAX_BASE = 4
RADIX_DESC_COLS = 5

# Per-group state `mMeta [G, RADIX_META_COLS]` int32 layout.
RADIX_META_N_SURE = 0
RADIX_META_N_BUCK = 1
RADIX_META_K1_ARRIVED = 2
RADIX_META_K2_ARRIVED = 3
RADIX_META_BIN1 = 4
RADIX_META_ABOVE1 = 5
RADIX_META_PREF22 = 6
RADIX_META_ABOVE22 = 7
RADIX_META_COLS = 8

# Shared-memory scratch slots above `sHist[0..2047]` (`sHist` total size = 2112).
_SHIST_ALLOC = 2112
_SHIST_WARP_SUM = 2048
_SHIST_WARP_MAX_BIN = 2056
_SHIST_OUT_BIN = 2080
_SHIST_OUT_ABOVE = 2081
_SHIST_SPILL_GT_CNT = 2082
_SHIST_SPILL_EQ_CNT = 2083
_SHIST_IS_LAST_CTA = 2090

_TORCH_TO_CUTE_SCORE = {
    **torch2cute_dtype_map,
    torch.float16: Float16,
}


# ===== Low-Level PTX Building Blocks =====


def _asm(
    res_ty,
    ptx: str,
    constraints: str,
    operands,
    *,
    side_effects=False,
    loc=None,
    ip=None,
):
    return llvm.inline_asm(
        res_ty,
        operands,
        ptx,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fp32_to_sortable_u32(v: Float32, *, loc=None, ip=None) -> Uint32:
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
def sortable_u32_to_fp32(k: Uint32, *, loc=None, ip=None) -> Float32:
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
def gt_u32(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Boolean:
    res = Int32(
        _asm(
            T.i32(),
            "{ .reg .pred p; setp.gt.u32 p, $1, $2; selp.b32 $0, 1, 0, p; }",
            "=r,r,r",
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )
    return res != Int32(0)


@dsl_user_op
def ge_u32(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Boolean:
    res = Int32(
        _asm(
            T.i32(),
            "{ .reg .pred p; setp.ge.u32 p, $1, $2; selp.b32 $0, 1, 0, p; }",
            "=r,r,r",
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )
    return res != Int32(0)


@dsl_user_op
def shr_u32(a: Uint32, shift: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            "shr.b32 $0, $1, $2;",
            "=r,r,r",
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Int32(shift).ir_value(loc=loc, ip=ip),
            ],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_cand_i64(ukey: Uint32, flat_idx: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            "{ .reg .b32 hi, lo; xor.b32 hi, $1, 0x80000000; not.b32 lo, $2; mov.b64 $0, {lo, hi}; }",
            "=l,r,r",
            [
                Uint32(ukey).ir_value(loc=loc, ip=ip),
                Int32(flat_idx).ir_value(loc=loc, ip=ip),
            ],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_cand_ukey(skey: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            "{ .reg .b32 hi, lo; mov.b64 {lo, hi}, $1; xor.b32 $0, hi, 0x80000000; }",
            "=r,l",
            [Int64(skey).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_cand_flat(skey: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            "{ .reg .b32 hi, lo; mov.b64 {lo, hi}, $1; not.b32 $0, lo; }",
            "=r,l",
            [Int64(skey).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atomic_add_acq_rel_gpu(
    base_ptr: cute.Pointer, offset_elems: Int32, val: Int32, *, loc=None, ip=None
) -> Int32:
    addr = base_ptr.toint(loc=loc, ip=ip) + Int64(offset_elems) * Int64(4)
    return Int32(
        _asm(
            T.i32(),
            "atom.global.acq_rel.gpu.add.s32 $0, [$1], $2;",
            "=r,l,r",
            [addr.ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atomic_max_relaxed_gpu_u32(
    base_ptr: cute.Pointer, offset_elems: Int64, val: Uint32, *, loc=None, ip=None
) -> Uint32:
    addr = base_ptr.toint(loc=loc, ip=ip) + offset_elems * Int64(4)
    return Uint32(
        _asm(
            T.i32(),
            "atom.global.relaxed.gpu.max.u32 $0, [$1], $2;",
            "=r,l,r",
            [addr.ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atomic_add_relaxed_gpu(
    base_ptr: cute.Pointer, offset_elems: Int64, val: Int32, *, loc=None, ip=None
) -> Int32:
    addr = base_ptr.toint(loc=loc, ip=ip) + offset_elems * Int64(4)
    return Int32(
        _asm(
            T.i32(),
            "atom.global.relaxed.gpu.add.s32 $0, [$1], $2;",
            "=r,l,r",
            [addr.ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def load_volatile_gmem_i32(
    base_ptr: cute.Pointer, offset_elems: Int64, *, loc=None, ip=None
) -> Int32:
    addr = base_ptr.toint(loc=loc, ip=ip) + offset_elems * Int64(4)
    return Int32(
        _asm(
            T.i32(),
            "ld.volatile.global.s32 $0, [$1];",
            "=r,l",
            [addr.ir_value(loc=loc, ip=ip)],
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def store_gmem_i32(
    base_ptr: cute.Pointer, offset_elems: Int64, val: Int32, *, loc=None, ip=None
) -> None:
    addr = base_ptr.toint(loc=loc, ip=ip) + offset_elems * Int64(4)
    _asm(
        None,
        "st.global.wb.s32 [$0], $1;",
        "l,r",
        [addr.ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def smem_red_inc_u32(
    smem_base_ptr: cute.Pointer, idx: Int32, pred: Boolean, *, loc=None, ip=None
) -> None:
    addr32 = smem_base_ptr.toint(loc=loc, ip=ip).to(Uint32) + Uint32(idx) * Uint32(4)
    p_i32 = Int32(cutlass.select_(pred, Int32(1), Int32(0)))
    _asm(
        None,
        "{ .reg .pred p; setp.ne.s32 p, $1, 0; @p red.relaxed.cta.shared.add.u32 [$0], 1; }",
        "r,r",
        [addr32.ir_value(loc=loc, ip=ip), p_i32.ir_value(loc=loc, ip=ip)],
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def smem_atomic_add_i32(
    smem_base_ptr: cute.Pointer, idx: Int32, val: Int32, *, loc=None, ip=None
) -> Int32:
    addr32 = smem_base_ptr.toint(loc=loc, ip=ip).to(Uint32) + Uint32(idx) * Uint32(4)
    return Int32(
        _asm(
            T.i32(),
            "atom.shared.add.s32 $0, [$1], $2;",
            "=r,r,r",
            [addr32.ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx_i32(val: Int32, src_lane: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            [
                Int32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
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


@dsl_user_op
def shfl_up_add_scan_16_i32(val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            "{\n"
            "  .reg .s32 acc, tmp;\n"
            "  .reg .pred p;\n"
            "  mov.s32 acc, $1;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 1, 16, 0xffffffff; @p add.s32 acc, acc, tmp;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 2, 16, 0xffffffff; @p add.s32 acc, acc, tmp;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 4, 16, 0xffffffff; @p add.s32 acc, acc, tmp;\n"
            "  shfl.sync.up.b32 tmp|p, acc, 8, 16, 0xffffffff; @p add.s32 acc, acc, tmp;\n"
            "  mov.s32 $0, acc;\n"
            "}",
            "=r,r",
            [Int32(val).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_bfly_sum_16_i32(val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            "{\n"
            "  .reg .s32 acc, tmp;\n"
            "  mov.s32 acc, $1;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 1, 31, 0xffffffff; add.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 2, 31, 0xffffffff; add.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 4, 31, 0xffffffff; add.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 8, 31, 0xffffffff; add.s32 acc, acc, tmp;\n"
            "  mov.s32 $0, acc;\n"
            "}",
            "=r,r",
            [Int32(val).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_bfly_min_16_i32(val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            "{\n"
            "  .reg .s32 acc, tmp;\n"
            "  mov.s32 acc, $1;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 1, 31, 0xffffffff; min.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 2, 31, 0xffffffff; min.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 4, 31, 0xffffffff; min.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 8, 31, 0xffffffff; min.s32 acc, acc, tmp;\n"
            "  mov.s32 $0, acc;\n"
            "}",
            "=r,r",
            [Int32(val).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_bfly_max_16_u32(val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            "{\n"
            "  .reg .u32 acc, tmp;\n"
            "  mov.b32 acc, $1;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 1, 31, 0xffffffff; max.u32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 2, 31, 0xffffffff; max.u32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 4, 31, 0xffffffff; max.u32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 8, 31, 0xffffffff; max.u32 acc, acc, tmp;\n"
            "  mov.b32 $0, acc;\n"
            "}",
            "=r,r",
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_reduce_max_i32(val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            "{\n"
            "  .reg .s32 acc, tmp;\n"
            "  mov.s32 acc, $1;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 16, 31, 0xffffffff; max.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 8,  31, 0xffffffff; max.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 4,  31, 0xffffffff; max.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 2,  31, 0xffffffff; max.s32 acc, acc, tmp;\n"
            "  shfl.sync.bfly.b32 tmp, acc, 1,  31, 0xffffffff; max.s32 acc, acc, tmp;\n"
            "  mov.s32 $0, acc;\n"
            "}",
            "=r,r",
            [Int32(val).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


# ===== Shared-Memory Suffix-Sum & Bitonic Helpers =====


@cute.jit
def pick_bin_smem(
    sHist,
    tid: Int32,
    warp_id: Int32,
    lane: Int32,
    need: Int32,
    items_per_thread: cutlass.Constexpr[int],
):
    # Parallel 256-thread suffix sum over `256 * items_per_thread` bins in `sHist`;
    # writes `(threshold_bin, strictly_above_count)` into `_SHIST_OUT_{BIN,ABOVE}`.
    IPT = const_expr(items_per_thread)
    b0 = tid * Int32(IPT)
    r_h = cute.make_rmem_tensor(IPT, Int32)
    t_sum = Int32(0)
    for bi in cutlass.range_constexpr(IPT):
        hv = sHist[b0 + Int32(bi)]
        r_h[bi] = hv
        t_sum = t_sum + hv

    w_incl = shfl_up_add_scan_i32(t_sum)
    if lane == 31:
        sHist[_SHIST_WARP_SUM + warp_id] = w_incl
    cute.arch.sync_threads()

    w_before = Int32(0)
    tot_all = Int32(0)
    for w in cutlass.range_constexpr(8):
        wv = sHist[_SHIST_WARP_SUM + w]
        if warp_id > Int32(w):
            w_before = w_before + wv
        tot_all = tot_all + wv
    eff_need = min(need, tot_all)
    excl = w_before + (w_incl - t_sum)

    best_b = Int32(0)
    p_cur = excl
    for bi in cutlass.range_constexpr(IPT):
        if (tot_all - p_cur) >= eff_need:
            best_b = b0 + Int32(bi)
        p_cur = p_cur + r_h[bi]
    w_max_b = warp_reduce_max_i32(best_b)
    if lane == 0:
        sHist[_SHIST_WARP_MAX_BIN + warp_id] = w_max_b
    cute.arch.sync_threads()

    g_max_b = Int32(0)
    for w in cutlass.range_constexpr(8):
        g_max_b = max(g_max_b, sHist[_SHIST_WARP_MAX_BIN + w])
    if (g_max_b >= b0) & (g_max_b < b0 + Int32(IPT)):
        off = g_max_b - b0
        sub_inc = r_h[0]
        for bi in cutlass.range_constexpr(1, IPT):
            if off >= Int32(bi):
                sub_inc = sub_inc + r_h[bi]
        sHist[_SHIST_OUT_BIN] = g_max_b
        sHist[_SHIST_OUT_ABOVE] = tot_all - (excl + sub_inc)
    cute.arch.sync_threads()


@cute.jit
def bitonic_sort_256_desc_i64(
    my_val: Int64, sScratch, tid: Int32, lane: Int32
) -> Int64:
    for log_k in cutlass.range_constexpr(1, 9):
        k_sz = const_expr(1 << log_k)
        desc_dir = (tid & Int32(k_sz)) == Int32(0)
        for log_j_rev in cutlass.range_constexpr(log_k):
            j_sz = const_expr(1 << (log_k - 1 - log_j_rev))
            if const_expr(j_sz >= 32):
                sScratch[2 * tid] = Int32(my_val & Int64(0xFFFFFFFF))
                sScratch[2 * tid + 1] = Int32(my_val >> Int64(32))
                cute.arch.sync_threads()
                peer = tid ^ Int32(j_sz)
                p_lo, p_hi = Uint32(sScratch[2 * peer]), sScratch[2 * peer + 1]
                p_val = (Int64(p_hi) << Int64(32)) | Int64(p_lo)
                keep_max = (desc_dir & (tid < peer)) | ((not desc_dir) & (tid > peer))
                my_val = Int64(
                    cutlass.select_(keep_max, max(my_val, p_val), min(my_val, p_val))
                )
                cute.arch.sync_threads()
            else:
                p_lo_i = cute.arch.shuffle_sync_bfly(
                    Int32(my_val & Int64(0xFFFFFFFF)), offset=j_sz
                )
                p_hi_i = cute.arch.shuffle_sync_bfly(
                    Int32(my_val >> Int64(32)), offset=j_sz
                )
                p_val = (Int64(p_hi_i) << Int64(32)) | Int64(Uint32(p_lo_i))
                peer_l = lane ^ Int32(j_sz)
                keep_max = (desc_dir & (lane < peer_l)) | (
                    (not desc_dir) & (lane > peer_l)
                )
                my_val = Int64(
                    cutlass.select_(keep_max, max(my_val, p_val), min(my_val, p_val))
                )
    return my_val


@cute.jit
def finish_hist1_and_pick_bin1(
    sHist,
    mHist1,
    mMeta,
    g: Int32,
    num_blocks: Int32,
    target_k: Int32,
    tid: Int32,
    warp_id: Int32,
    lane: Int32,
):
    # Merges CTA-local `sHist[0..2047]` into `mHist1`; the last-arriving CTA picks
    # `(bin1, above1)` into `mMeta` and self-resets `mHist1` and arrival counters.
    cute.arch.sync_threads()
    for z in cutlass.range_constexpr(8):
        b = z * 256 + tid
        cnt = sHist[b]
        if cnt > Int32(0):
            atomic_add_relaxed_gpu(
                mHist1.iterator, Int64(g) * Int64(RADIX_HIST_BINS) + Int64(b), cnt
            )

    cute.arch.sync_threads()
    base_m = g * Int32(RADIX_META_COLS)
    if tid == 0:
        tkt = atomic_add_acq_rel_gpu(
            mMeta.iterator, base_m + Int32(RADIX_META_K1_ARRIVED), Int32(1)
        )
        sHist[_SHIST_IS_LAST_CTA] = Int32(
            cutlass.select_(tkt == num_blocks - Int32(1), Int32(1), Int32(0))
        )
    cute.arch.sync_threads()

    if sHist[_SHIST_IS_LAST_CTA] != Int32(0):
        for z in cutlass.range_constexpr(8):
            b = z * 256 + tid
            g_off = Int64(g) * Int64(RADIX_HIST_BINS) + Int64(b)
            sHist[b] = load_volatile_gmem_i32(mHist1.iterator, g_off)
            store_gmem_i32(mHist1.iterator, g_off, Int32(0))
        if tid == 0:
            store_gmem_i32(
                mMeta.iterator,
                Int64(base_m + Int32(RADIX_META_K1_ARRIVED)),
                Int32(0),
            )
            store_gmem_i32(
                mMeta.iterator, Int64(base_m + Int32(RADIX_META_N_SURE)), Int32(0)
            )
            store_gmem_i32(
                mMeta.iterator, Int64(base_m + Int32(RADIX_META_N_BUCK)), Int32(0)
            )
        cute.arch.sync_threads()

        pick_bin_smem(sHist, tid, warp_id, lane, target_k, 8)
        if tid == 0:
            mMeta[g, RADIX_META_BIN1] = sHist[_SHIST_OUT_BIN]
            mMeta[g, RADIX_META_ABOVE1] = sHist[_SHIST_OUT_ABOVE]


# ===== Shared Radix Pass-2 / Collect / Finalize Kernels =====


class _RadixHist2Kernel:
    def __init__(self, use_tile_max: bool, skip_zero_key: bool):
        self.use_tile_max = bool(use_tile_max)
        self.skip_zero_key = bool(skip_zero_key)

    @cute.kernel
    def kernel(
        self,
        mKeys: cute.Tensor,
        mFlatTileMax: cute.Tensor,
        mRadixDesc: cute.Tensor,
        mHist2: cute.Tensor,
        mMeta: cute.Tensor,
        num_flat_tiles: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, tile_id, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane = tid % 32

        smem = cutlass.memory.SmemAllocator()
        sHist = smem.allocate_tensor(
            Int32, cute.make_layout(_SHIST_ALLOC), byte_alignment=16
        )

        cand_base = mRadixDesc[g, RADIX_DESC_CAND_BASE]
        total = Int32(mRadixDesc[g, RADIX_DESC_TOTAL_LEN])
        target = Int32(mRadixDesc[g, RADIX_DESC_TARGET_K])
        fmax_base = mRadixDesc[g, RADIX_DESC_FMAX_BASE]
        bin1 = Uint32(mMeta[g, RADIX_META_BIN1])
        t_base = tile_id * Int32(RADIX_FLAT_TILE_SIZE)

        tile_active = t_base < total
        if const_expr(self.use_tile_max):
            if tile_active:
                tmax_uk = Uint32(mFlatTileMax[fmax_base + Int64(tile_id)])
                tile_active = (tmax_uk != Uint32(0)) & ge_u32(
                    shr_u32(tmax_uk, Int32(21)), bin1
                )

        if tile_active:
            for z in cutlass.range_constexpr(8):
                sHist[z * 256 + tid] = Int32(0)
            cute.arch.sync_threads()

            for i in cutlass.range_constexpr(16):
                idx = t_base + Int32(i * 256) + tid
                if idx < total:
                    uk = Uint32(mKeys[cand_base + Int64(idx)])
                    valid = (
                        (uk != Uint32(0))
                        if const_expr(self.skip_zero_key)
                        else Boolean(True)
                    )
                    ok = valid & (shr_u32(uk, Int32(21)) == bin1)
                    smem_red_inc_u32(
                        sHist.iterator,
                        Int32(shr_u32(uk, Int32(10)) & Uint32(0x7FF)),
                        ok,
                    )
            cute.arch.sync_threads()

            for z in cutlass.range_constexpr(8):
                b = z * 256 + tid
                cnt = sHist[b]
                if cnt > Int32(0):
                    atomic_add_relaxed_gpu(
                        mHist2.iterator,
                        Int64(g) * Int64(RADIX_HIST_BINS) + Int64(b),
                        cnt,
                    )
            cute.arch.sync_threads()

        base_m = g * Int32(RADIX_META_COLS)
        if tid == 0:
            tkt = atomic_add_acq_rel_gpu(
                mMeta.iterator, base_m + Int32(RADIX_META_K2_ARRIVED), Int32(1)
            )
            sHist[_SHIST_IS_LAST_CTA] = Int32(
                cutlass.select_(tkt == num_flat_tiles - Int32(1), Int32(1), Int32(0))
            )
        cute.arch.sync_threads()

        if sHist[_SHIST_IS_LAST_CTA] != Int32(0):
            above1 = mMeta[g, RADIX_META_ABOVE1]
            for z in cutlass.range_constexpr(8):
                b = z * 256 + tid
                g_off = Int64(g) * Int64(RADIX_HIST_BINS) + Int64(b)
                sHist[b] = load_volatile_gmem_i32(mHist2.iterator, g_off)
                store_gmem_i32(mHist2.iterator, g_off, Int32(0))
            if tid == 0:
                store_gmem_i32(
                    mMeta.iterator,
                    Int64(base_m + Int32(RADIX_META_K2_ARRIVED)),
                    Int32(0),
                )
            cute.arch.sync_threads()

            rem = max(target - above1, Int32(0))
            pick_bin_smem(sHist, tid, warp_id, lane, rem, 8)
            if tid == 0:
                mMeta[g, RADIX_META_PREF22] = (Int32(bin1) << Int32(11)) | sHist[
                    _SHIST_OUT_BIN
                ]
                mMeta[g, RADIX_META_ABOVE22] = above1 + sHist[_SHIST_OUT_ABOVE]

    @cute.jit
    def __call__(
        self,
        mKeys,
        mFlatTileMax,
        mRadixDesc,
        mHist2,
        mMeta,
        num_flat_tiles: Int32,
        stream: cuda.CUstream,
    ):
        G = mRadixDesc.shape[0]
        self.kernel(
            mKeys, mFlatTileMax, mRadixDesc, mHist2, mMeta, num_flat_tiles
        ).launch(
            grid=[G, num_flat_tiles, 1],
            block=[256, 1, 1],
            smem=_SHIST_ALLOC * 4 + 128,
            stream=stream,
        )


class _RadixCollectKernel:
    def __init__(self, use_tile_max: bool, skip_zero_key: bool, has_payload: bool):
        self.use_tile_max = bool(use_tile_max)
        self.skip_zero_key = bool(skip_zero_key)
        self.has_payload = bool(has_payload)

    @cute.kernel
    def kernel(
        self,
        mKeys: cute.Tensor,
        mPayload: cute.Tensor,
        mFlatTileMax: cute.Tensor,
        mRadixDesc: cute.Tensor,
        mMeta: cute.Tensor,
        mSure: cute.Tensor,
        mBucket: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, tile_id, _ = cute.arch.block_idx()

        smem = cutlass.memory.SmemAllocator()
        sCnt = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)

        cand_base = mRadixDesc[g, RADIX_DESC_CAND_BASE]
        total = Int32(mRadixDesc[g, RADIX_DESC_TOTAL_LEN])
        target = Int32(mRadixDesc[g, RADIX_DESC_TARGET_K])
        out0 = Int32(mRadixDesc[g, RADIX_DESC_OUT_BASE])
        fmax_base = mRadixDesc[g, RADIX_DESC_FMAX_BASE]
        pref22 = Uint32(mMeta[g, RADIX_META_PREF22])
        t_base = tile_id * Int32(RADIX_FLAT_TILE_SIZE)

        tile_active = t_base < total
        if const_expr(self.use_tile_max):
            if tile_active:
                tmax_uk = Uint32(mFlatTileMax[fmax_base + Int64(tile_id)])
                tile_active = (tmax_uk != Uint32(0)) & ge_u32(
                    shr_u32(tmax_uk, Int32(10)), pref22
                )
                # All warps must read `tmax_uk` before `tid == 0` resets `mFlatTileMax`.
                cute.arch.sync_threads()
                if tid == 0:
                    store_gmem_i32(
                        mFlatTileMax.iterator, fmax_base + Int64(tile_id), Int32(0)
                    )

        if tile_active:
            if tid < 4:
                sCnt[tid] = Int32(0)
            cute.arch.sync_threads()

            r_uk = cute.make_rmem_tensor(16, Uint32)
            r_valid = cute.make_rmem_tensor(16, Int32)
            for i in cutlass.range_constexpr(16):
                idx = t_base + Int32(i * 256) + tid
                uk = Uint32(0)
                v_ok = Boolean(False)
                if idx < total:
                    uk = Uint32(mKeys[cand_base + Int64(idx)])
                    v_ok = (
                        (uk != Uint32(0))
                        if const_expr(self.skip_zero_key)
                        else Boolean(True)
                    )
                r_uk[i] = uk
                r_valid[i] = Int32(cutlass.select_(v_ok, Int32(1), Int32(0)))
                uk_p22 = shr_u32(uk, Int32(10))
                if v_ok & gt_u32(uk_p22, pref22):
                    smem_red_inc_u32(sCnt.iterator, Int32(0), Boolean(True))
                elif v_ok & (uk_p22 == pref22):
                    smem_red_inc_u32(sCnt.iterator, Int32(1), Boolean(True))
            cute.arch.sync_threads()

            base_m = Int64(g * Int32(RADIX_META_COLS))
            if tid == 0:
                if sCnt[0] > Int32(0):
                    sCnt[2] = atomic_add_relaxed_gpu(
                        mMeta.iterator, base_m + Int64(RADIX_META_N_SURE), sCnt[0]
                    )
                if sCnt[1] > Int32(0):
                    sCnt[3] = atomic_add_relaxed_gpu(
                        mMeta.iterator, base_m + Int64(RADIX_META_N_BUCK), sCnt[1]
                    )
                sCnt[4] = Int32(0)
                sCnt[5] = Int32(0)
            cute.arch.sync_threads()

            if (sCnt[0] > Int32(0)) | (sCnt[1] > Int32(0)):
                sure_base = sCnt[2]
                buck_base = sCnt[3]
                for i in cutlass.range_constexpr(16):
                    uk = r_uk[i]
                    v_ok = r_valid[i] != Int32(0)
                    idx = t_base + Int32(i * 256) + tid
                    uk_p22 = shr_u32(uk, Int32(10))
                    if v_ok & gt_u32(uk_p22, pref22):
                        pay = (
                            mPayload[cand_base + Int64(idx)]
                            if const_expr(self.has_payload)
                            else idx
                        )
                        pos = sure_base + smem_atomic_add_i32(
                            sCnt.iterator, Int32(4), Int32(1)
                        )
                        if pos < target:
                            mSure[out0 + pos] = pack_cand_i64(uk, pay)
                    elif v_ok & (uk_p22 == pref22):
                        pay = (
                            mPayload[cand_base + Int64(idx)]
                            if const_expr(self.has_payload)
                            else idx
                        )
                        pos = buck_base + smem_atomic_add_i32(
                            sCnt.iterator, Int32(5), Int32(1)
                        )
                        if pos < Int32(RADIX_BUCKET_CAP):
                            mBucket[g, pos] = pack_cand_i64(uk, pay)

    @cute.jit
    def __call__(
        self,
        mKeys,
        mPayload,
        mFlatTileMax,
        mRadixDesc,
        mMeta,
        mSure,
        mBucket,
        num_flat_tiles: Int32,
        stream: cuda.CUstream,
    ):
        G = mRadixDesc.shape[0]
        self.kernel(
            mKeys, mPayload, mFlatTileMax, mRadixDesc, mMeta, mSure, mBucket
        ).launch(
            grid=[G, num_flat_tiles, 1],
            block=[256, 1, 1],
            smem=128,
            stream=stream,
        )


class _RadixFinalizeKernel:
    def __init__(self, skip_zero_key: bool, has_payload: bool, sorted_output: bool):
        self.skip_zero_key = bool(skip_zero_key)
        self.has_payload = bool(has_payload)
        self.sorted_output = bool(sorted_output)

    @cute.kernel
    def kernel(
        self,
        mKeys: cute.Tensor,
        mPayload: cute.Tensor,
        mRadixDesc: cute.Tensor,
        mMeta: cute.Tensor,
        mSure: cute.Tensor,
        mBucket: cute.Tensor,
        mSpill: cute.Tensor,
        mRankedOut: cute.Tensor,
        rank_progs: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, pid, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane = tid % 32

        smem = cutlass.memory.SmemAllocator()
        sHist = smem.allocate_tensor(
            Int32, cute.make_layout(_SHIST_ALLOC), byte_alignment=16
        )

        cand_base = mRadixDesc[g, RADIX_DESC_CAND_BASE]
        total = Int32(mRadixDesc[g, RADIX_DESC_TOTAL_LEN])
        target = Int32(mRadixDesc[g, RADIX_DESC_TARGET_K])
        out0 = Int32(mRadixDesc[g, RADIX_DESC_OUT_BASE])
        n_sure = min(mMeta[g, RADIX_META_N_SURE], target)

        if pid < rank_progs:
            if const_expr(self.sorted_output):
                item_i = pid * Int32(RADIX_RANK_SLICE) + (tid // 8)
                sub_l = tid % 8
                if item_i < n_sure:
                    my_sk = mSure[out0 + item_i]
                    cnt_gt = Int32(0)
                    j = sub_l
                    while j < n_sure:
                        if mSure[out0 + j] > my_sk:
                            cnt_gt = cnt_gt + Int32(1)
                        j = j + Int32(8)
                    for sh_r in cutlass.range_constexpr(3):
                        cnt_gt = cnt_gt + cute.arch.shuffle_sync_bfly(
                            cnt_gt, offset=1 << sh_r
                        )
                    if sub_l == 0:
                        mRankedOut[out0 + cnt_gt] = my_sk
            else:
                idx_u = pid * Int32(256) + tid
                if idx_u < n_sure:
                    mRankedOut[out0 + idx_u] = mSure[out0 + idx_u]
        else:
            need = target - n_sure
            if need > Int32(0):
                n_buck = mMeta[g, RADIX_META_N_BUCK]
                if n_buck <= Int32(RADIX_BUCKET_CAP):
                    sk_in = Int64(-9223372036854775808)
                    if tid < n_buck:
                        sk_in = mBucket[g, tid]
                    my_val = bitonic_sort_256_desc_i64(sk_in, sHist, tid, lane)
                    if tid < need:
                        mRankedOut[out0 + n_sure + tid] = my_val
                else:
                    # > 256 candidates share the 22-bit threshold bin: 10-bit pass finds
                    # exact 32-bit `thresh`, collects strictly `> thresh` plus `ties_need`
                    # items at `== thresh`, and ranks `need` items when `sorted_output`.
                    for z in cutlass.range_constexpr(4):
                        sHist[z * 256 + tid] = Int32(0)
                    cute.arch.sync_threads()

                    pref22 = Uint32(mMeta[g, RADIX_META_PREF22])
                    idx_s = tid
                    while idx_s < total:
                        uk = Uint32(mKeys[cand_base + Int64(idx_s)])
                        v_ok = (
                            (uk != Uint32(0))
                            if const_expr(self.skip_zero_key)
                            else Boolean(True)
                        )
                        ok = v_ok & (shr_u32(uk, Int32(10)) == pref22)
                        smem_red_inc_u32(sHist.iterator, Int32(uk & Uint32(0x3FF)), ok)
                        idx_s = idx_s + Int32(256)
                    cute.arch.sync_threads()

                    pick_bin_smem(sHist, tid, warp_id, lane, need, 4)
                    thresh = (pref22 << Uint32(10)) | Uint32(sHist[_SHIST_OUT_BIN])
                    above32 = sHist[_SHIST_OUT_ABOVE]
                    ties_need = need - above32
                    if tid == 0:
                        sHist[_SHIST_SPILL_GT_CNT] = Int32(0)
                    cute.arch.sync_threads()

                    # Lockstep 256-wide chunks with ordered prefix scan on `uk == thresh`
                    # guarantee deterministic tie selection across threads and TP ranks.
                    eq_so_far = Int32(0)
                    base_c = Int32(0)
                    while base_c < total:
                        idx_c = base_c + tid
                        in_c = idx_c < total
                        uk = Uint32(0)
                        v_ok = Boolean(False)
                        if in_c:
                            uk = Uint32(mKeys[cand_base + Int64(idx_c)])
                            v_ok = (
                                (uk != Uint32(0))
                                if const_expr(self.skip_zero_key)
                                else Boolean(True)
                            )
                        in_p22 = v_ok & (shr_u32(uk, Int32(10)) == pref22)
                        is_gt = in_p22 & gt_u32(uk, thresh)
                        is_eq = in_p22 & (uk == thresh)

                        if is_gt:
                            pos = smem_atomic_add_i32(
                                sHist.iterator,
                                Int32(_SHIST_SPILL_GT_CNT),
                                Int32(1),
                            )
                            if pos < above32:
                                pay = (
                                    mPayload[cand_base + Int64(idx_c)]
                                    if const_expr(self.has_payload)
                                    else idx_c
                                )
                                if const_expr(self.sorted_output):
                                    mSpill[out0 + pos] = pack_cand_i64(uk, pay)
                                else:
                                    mRankedOut[out0 + n_sure + pos] = pack_cand_i64(
                                        uk, pay
                                    )

                        if eq_so_far < ties_need:
                            eq_i = Int32(cutlass.select_(is_eq, Int32(1), Int32(0)))
                            eq_w_inc = shfl_up_add_scan_i32(eq_i)
                            if lane == 31:
                                sHist[_SHIST_WARP_SUM + warp_id] = eq_w_inc
                            cute.arch.sync_threads()

                            eq_before_w = Int32(0)
                            chunk_eq_tot = Int32(0)
                            for w in cutlass.range_constexpr(8):
                                wv = sHist[_SHIST_WARP_SUM + w]
                                if warp_id > Int32(w):
                                    eq_before_w = eq_before_w + wv
                                chunk_eq_tot = chunk_eq_tot + wv
                            t_pos = eq_so_far + eq_before_w + (eq_w_inc - eq_i)
                            if is_eq & (t_pos < ties_need):
                                pay = (
                                    mPayload[cand_base + Int64(idx_c)]
                                    if const_expr(self.has_payload)
                                    else idx_c
                                )
                                if const_expr(self.sorted_output):
                                    mSpill[out0 + above32 + t_pos] = pack_cand_i64(
                                        uk, pay
                                    )
                                else:
                                    mRankedOut[out0 + n_sure + above32 + t_pos] = (
                                        pack_cand_i64(uk, pay)
                                    )
                            eq_so_far = eq_so_far + chunk_eq_tot
                            cute.arch.sync_threads()
                        base_c = base_c + Int32(256)
                    cute.arch.sync_threads()

                    if const_expr(self.sorted_output):
                        s0 = Int32(0)
                        while s0 < need:
                            it = s0 + (tid // 8)
                            sl = tid % 8
                            if it < need:
                                msk = mSpill[out0 + it]
                                cgt = Int32(0)
                                jj = sl
                                while jj < need:
                                    if mSpill[out0 + jj] > msk:
                                        cgt = cgt + Int32(1)
                                    jj = jj + Int32(8)
                                for shr in cutlass.range_constexpr(3):
                                    cgt = cgt + cute.arch.shuffle_sync_bfly(
                                        cgt, offset=1 << shr
                                    )
                                if sl == 0:
                                    mRankedOut[out0 + n_sure + cgt] = msk
                            s0 = s0 + Int32(RADIX_RANK_SLICE)

    @cute.jit
    def __call__(
        self,
        mKeys,
        mPayload,
        mRadixDesc,
        mMeta,
        mSure,
        mBucket,
        mSpill,
        mRankedOut,
        rank_progs: Int32,
        stream: cuda.CUstream,
    ):
        G = mRadixDesc.shape[0]
        self.kernel(
            mKeys,
            mPayload,
            mRadixDesc,
            mMeta,
            mSure,
            mBucket,
            mSpill,
            mRankedOut,
            rank_progs,
        ).launch(
            grid=[G, rank_progs + Int32(1), 1],
            block=[256, 1, 1],
            smem=_SHIST_ALLOC * 4 + 128,
            stream=stream,
        )


@functools.cache
def _compile_radix_tail(
    use_tile_max: bool,
    skip_zero_key: bool,
    has_payload: bool,
    sorted_output: bool,
):
    s_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    def sym1d(ty):
        return make_fake_tensor(ty, (cute.sym_int(),), leading_dim=0, divisibility=1)

    f_desc = make_fake_tensor(
        Int64, (cute.sym_int(), RADIX_DESC_COLS), leading_dim=1, divisibility=1
    )
    f_hist = make_fake_tensor(
        Int32, (cute.sym_int(), RADIX_HIST_BINS), leading_dim=1, divisibility=1
    )
    f_meta = make_fake_tensor(
        Int32, (cute.sym_int(), RADIX_META_COLS), leading_dim=1, divisibility=1
    )
    f_buck = make_fake_tensor(
        Int64, (cute.sym_int(), RADIX_BUCKET_CAP), leading_dim=1, divisibility=1
    )

    k2 = cute.compile(
        _RadixHist2Kernel(use_tile_max, skip_zero_key),
        sym1d(Int32),
        sym1d(Int32),
        f_desc,
        f_hist,
        f_meta,
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    k3 = cute.compile(
        _RadixCollectKernel(use_tile_max, skip_zero_key, has_payload),
        sym1d(Int32),
        sym1d(Int32),
        sym1d(Int32),
        f_desc,
        f_meta,
        sym1d(Int64),
        f_buck,
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    k4 = cute.compile(
        _RadixFinalizeKernel(skip_zero_key, has_payload, sorted_output),
        sym1d(Int32),
        sym1d(Int32),
        f_desc,
        f_meta,
        sym1d(Int64),
        f_buck,
        sym1d(Int64),
        sym1d(Int64),
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    return k2, k3, k4


def upload_desc_async(rows: list[list[int]], device: torch.device) -> torch.Tensor:
    # Fresh pinned host tensor per launch: PyTorch's caching host allocator tracks
    # the enqueued stream event and never reuses the buffer before H2D completes.
    return torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(
        device, non_blocking=True
    )


def stream_pool_key(device: torch.device) -> tuple[int, int]:
    idx = device.index or 0
    return idx, int(torch.cuda.current_stream(device).cuda_stream)


class RadixWorkspaceState:
    # Self-resetting histogram & metadata state for one logical radix selector stage.

    def __init__(self, device: torch.device, init_groups: int = 64):
        self.device = device
        self.hist1 = torch.zeros(
            (init_groups, RADIX_HIST_BINS), dtype=torch.int32, device=device
        )
        self.hist2 = torch.zeros(
            (init_groups, RADIX_HIST_BINS), dtype=torch.int32, device=device
        )
        self.meta = torch.zeros(
            (init_groups, RADIX_META_COLS), dtype=torch.int32, device=device
        )
        self.flat_tmax = torch.zeros((65536,), dtype=torch.int32, device=device)
        self.dummy_i32_1d = torch.zeros((1,), dtype=torch.int32, device=device)
        self.dummy_i64_1d = torch.zeros((1,), dtype=torch.int64, device=device)

    def ensure(self, num_groups: int, total_flat_tiles: int = 1) -> None:
        if num_groups > self.meta.shape[0]:
            cap = max(num_groups, self.meta.shape[0] * 2)
            self.hist1 = torch.zeros(
                (cap, RADIX_HIST_BINS), dtype=torch.int32, device=self.device
            )
            self.hist2 = torch.zeros(
                (cap, RADIX_HIST_BINS), dtype=torch.int32, device=self.device
            )
            self.meta = torch.zeros(
                (cap, RADIX_META_COLS), dtype=torch.int32, device=self.device
            )
        if total_flat_tiles > self.flat_tmax.shape[0]:
            fcap = max(total_flat_tiles, self.flat_tmax.shape[0] * 2)
            self.flat_tmax = torch.zeros((fcap,), dtype=torch.int32, device=self.device)

    def upload_radix_desc(self, rows: list[list[int]]) -> torch.Tensor:
        self.ensure(len(rows))
        return upload_desc_async(rows, self.device)


def launch_radix_topk_from_hist1(
    *,
    keys_u32: torch.Tensor,
    radix_desc: torch.Tensor,
    state: RadixWorkspaceState,
    num_groups: int,
    total_out_k: int,
    max_len_g: int,
    max_k_g: int,
    payload_i32: Optional[torch.Tensor] = None,
    use_tile_max: bool = False,
    total_flat_tiles: int = 1,
    skip_zero_key: bool = False,
    sorted_output: bool = True,
    ranked_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    device = keys_u32.device
    alloc_out = max(total_out_k, 1)
    if ranked_out is None:
        ranked_out = torch.empty(alloc_out, dtype=torch.int64, device=device)

    sure = torch.empty(alloc_out, dtype=torch.int64, device=device)
    bucket = torch.empty(
        (num_groups, RADIX_BUCKET_CAP), dtype=torch.int64, device=device
    )
    spill = (
        torch.empty(alloc_out, dtype=torch.int64, device=device)
        if sorted_output
        else state.dummy_i64_1d
    )

    has_payload = payload_i32 is not None
    pay_arg = payload_i32 if has_payload else state.dummy_i32_1d
    fmax_arg = (
        state.flat_tmax[: max(total_flat_tiles, 1)]
        if use_tile_max
        else state.dummy_i32_1d
    )

    num_flat_tiles = max(
        (max_len_g + RADIX_FLAT_TILE_SIZE - 1) // RADIX_FLAT_TILE_SIZE, 1
    )
    rank_progs = (
        max((max_k_g + RADIX_RANK_SLICE - 1) // RADIX_RANK_SLICE, 1)
        if sorted_output
        else max((max_k_g + 255) // 256, 1)
    )

    k2, k3, k4 = _compile_radix_tail(
        use_tile_max, skip_zero_key, has_payload, sorted_output
    )
    hist2 = state.hist2[:num_groups]
    meta = state.meta[:num_groups]

    k2(keys_u32, fmax_arg, radix_desc, hist2, meta, int(num_flat_tiles))
    k3(
        keys_u32,
        pay_arg,
        fmax_arg,
        radix_desc,
        meta,
        sure,
        bucket,
        int(num_flat_tiles),
    )
    k4(
        keys_u32,
        pay_arg,
        radix_desc,
        meta,
        sure,
        bucket,
        spill,
        ranked_out,
        int(rank_progs),
    )
    return ranked_out


# ===== Standalone Public Entry Point (`sampling.cutedsl_radix_topk`) =====


class _StandaloneHist1Kernel:
    @cute.kernel
    def kernel(
        self,
        mScores: cute.Tensor,
        mRadixDesc: cute.Tensor,
        mKeys: cute.Tensor,
        mHist1: cute.Tensor,
        mMeta: cute.Tensor,
        num_blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, pid, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane = tid % 32

        smem = cutlass.memory.SmemAllocator()
        sHist = smem.allocate_tensor(
            Int32, cute.make_layout(_SHIST_ALLOC), byte_alignment=16
        )
        for z in cutlass.range_constexpr(8):
            sHist[z * 256 + tid] = Int32(0)
        cute.arch.sync_threads()

        cand_base = mRadixDesc[g, RADIX_DESC_CAND_BASE]
        total = Int32(mRadixDesc[g, RADIX_DESC_TOTAL_LEN])
        target = Int32(mRadixDesc[g, RADIX_DESC_TARGET_K])
        t_base = pid * Int32(RADIX_FLAT_TILE_SIZE)

        for i in cutlass.range_constexpr(16):
            idx = t_base + Int32(i * 256) + tid
            if idx < total:
                sc = Float32(mScores[cand_base + Int64(idx)])
                uk = fp32_to_sortable_u32(sc)
                mKeys[cand_base + Int64(idx)] = Int32(uk)
                smem_red_inc_u32(
                    sHist.iterator, Int32(shr_u32(uk, Int32(21))), Boolean(True)
                )

        finish_hist1_and_pick_bin1(
            sHist, mHist1, mMeta, g, num_blocks, target, tid, warp_id, lane
        )

    @cute.jit
    def __call__(
        self,
        mScores,
        mRadixDesc,
        mKeys,
        mHist1,
        mMeta,
        num_blocks: Int32,
        stream: cuda.CUstream,
    ):
        G = mRadixDesc.shape[0]
        self.kernel(mScores, mRadixDesc, mKeys, mHist1, mMeta, num_blocks).launch(
            grid=[G, num_blocks, 1],
            block=[256, 1, 1],
            smem=_SHIST_ALLOC * 4 + 128,
            stream=stream,
        )


class _UnpackRankedKernel:
    @cute.kernel
    def kernel(
        self,
        mRanked: cute.Tensor,
        mOutVals: cute.Tensor,
        mOutIdx: cute.Tensor,
        total_out: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * Int32(256) + tid
        if i < total_out:
            sk = mRanked[i]
            mOutVals[i] = sortable_u32_to_fp32(unpack_cand_ukey(sk))
            mOutIdx[i] = Int64(unpack_cand_flat(sk))

    @cute.jit
    def __call__(
        self, mRanked, mOutVals, mOutIdx, total_out: Int32, stream: cuda.CUstream
    ):
        self.kernel(mRanked, mOutVals, mOutIdx, total_out).launch(
            grid=[cute.ceil_div(max(total_out, Int32(1)), 256), 1, 1],
            block=[256, 1, 1],
            stream=stream,
        )


@functools.cache
def _compile_standalone_helpers(score_dtype: torch.dtype):
    c_ty = _TORCH_TO_CUTE_SCORE[score_dtype]
    s_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    def sym1d(ty):
        return make_fake_tensor(ty, (cute.sym_int(),), leading_dim=0, divisibility=1)

    f_desc = make_fake_tensor(
        Int64, (cute.sym_int(), RADIX_DESC_COLS), leading_dim=1, divisibility=1
    )
    f_hist = make_fake_tensor(
        Int32, (cute.sym_int(), RADIX_HIST_BINS), leading_dim=1, divisibility=1
    )
    f_meta = make_fake_tensor(
        Int32, (cute.sym_int(), RADIX_META_COLS), leading_dim=1, divisibility=1
    )

    k_h1 = cute.compile(
        _StandaloneHist1Kernel(),
        sym1d(c_ty),
        f_desc,
        sym1d(Int32),
        f_hist,
        f_meta,
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    k_unp = cute.compile(
        _UnpackRankedKernel(),
        sym1d(Int64),
        sym1d(Float32),
        sym1d(Int64),
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    return k_h1, k_unp


_STANDALONE_STATES: dict[tuple[int, int], RadixWorkspaceState] = {}


def _get_standalone_state(device: torch.device) -> RadixWorkspaceState:
    key = stream_pool_key(device)
    st = _STANDALONE_STATES.get(key)
    if st is None:
        st = RadixWorkspaceState(device)
        _STANDALONE_STATES[key] = st
    return st


def cutedsl_radix_topk(
    scores: torch.Tensor,
    k: int | Sequence[int],
    *,
    group_offsets: Optional[Sequence[int]] = None,
    sorted: bool = True,
    workspace: Optional[RadixWorkspaceState] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CuTe-DSL multi-group 2048-bin radix top-k over rectangular `[B, N]` or ragged `1-D` `scores`.

    Supports `float32`, `bfloat16`, and `float16` on SM90/SM100/SM120+, arbitrary segment
    lengths `N_g >= 0`, per-group `k_g >= 0` (clamped to `min(k_g, N_g)`), and zero-memset
    CUDA Graph capture/replay.
    Returns `(values_fp32, indices_int64)` shaped `[B, min(k, N)]` for rectangular inputs
    with uniform `k`, or concatenated `1-D` `[sum(min(k_g, N_g))]` when `group_offsets` or
    per-group `k` is given.
    """
    if not scores.is_cuda or scores.dtype not in _TORCH_TO_CUTE_SCORE:
        raise ValueError(
            f"scores must be a CUDA float32/bfloat16/float16 tensor, got {scores.device} {scores.dtype}"
        )
    device = scores.device
    is_rect = scores.ndim == 2 and group_offsets is None and isinstance(k, int)
    if scores.ndim == 2 and group_offsets is None:
        bsz, cols = scores.shape
        if bsz <= 0:
            raise ValueError(
                f"2-D scores must have B > 0, got shape {tuple(scores.shape)}"
            )
        flat_scores = scores.contiguous().view(-1)
        g_offs = [g * cols for g in range(bsz + 1)]
    elif scores.ndim == 1 and group_offsets is not None:
        flat_scores = scores.contiguous()
        g_offs = [int(x) for x in group_offsets]
        if len(g_offs) < 2:
            raise ValueError(
                f"group_offsets must contain at least 2 elements, got {len(g_offs)}"
            )
        if g_offs[0] < 0 or g_offs[-1] > flat_scores.numel():
            raise ValueError(
                f"group_offsets [{g_offs[0]}..{g_offs[-1]}] out of bounds for numel={flat_scores.numel()}"
            )
        for i in range(len(g_offs) - 1):
            if g_offs[i] > g_offs[i + 1]:
                raise ValueError(
                    f"group_offsets must be non-decreasing, got {g_offs[i]} > {g_offs[i + 1]} at index {i}"
                )
        bsz = len(g_offs) - 1
    else:
        raise ValueError("scores must be 2-D [B, N] or 1-D with group_offsets")

    if isinstance(k, int):
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        ks = [int(k)] * bsz
    else:
        ks = [int(x) for x in k]
        if len(ks) != bsz:
            raise ValueError(
                f"per-group k length ({len(ks)}) must equal num_groups ({bsz})"
            )
        if any(x < 0 for x in ks):
            raise ValueError(f"all per-group k values must be non-negative, got {ks}")

    out_offs = [0]
    desc_rows = []
    max_len_g = 1
    max_k_g = 1
    for g in range(bsz):
        st_i = g_offs[g]
        ln_i = g_offs[g + 1] - st_i
        tg_i = min(ks[g], ln_i)
        desc_rows.append([st_i, ln_i, tg_i, out_offs[-1], 0])
        out_offs.append(out_offs[-1] + tg_i)
        max_len_g = max(max_len_g, ln_i)
        max_k_g = max(max_k_g, tg_i)

    total_out = out_offs[-1]
    if total_out == 0:
        out_vals = torch.empty(0, dtype=torch.float32, device=device)
        out_idx = torch.empty(0, dtype=torch.int64, device=device)
        if is_rect:
            return out_vals.view(bsz, 0), out_idx.view(bsz, 0)
        return out_vals, out_idx

    state = workspace if workspace is not None else _get_standalone_state(device)
    rdesc = state.upload_radix_desc(desc_rows)
    keys_buf = torch.empty(
        max(flat_scores.numel(), 1), dtype=torch.int32, device=device
    )
    num_blocks = max((max_len_g + RADIX_FLAT_TILE_SIZE - 1) // RADIX_FLAT_TILE_SIZE, 1)

    k_h1, k_unp = _compile_standalone_helpers(flat_scores.dtype)
    k_h1(
        flat_scores,
        rdesc,
        keys_buf,
        state.hist1[:bsz],
        state.meta[:bsz],
        int(num_blocks),
    )
    ranked = launch_radix_topk_from_hist1(
        keys_u32=keys_buf,
        radix_desc=rdesc,
        state=state,
        num_groups=bsz,
        total_out_k=total_out,
        max_len_g=max_len_g,
        max_k_g=max_k_g,
        sorted_output=sorted,
    )

    out_vals = torch.empty(total_out, dtype=torch.float32, device=device)
    out_idx = torch.empty(total_out, dtype=torch.int64, device=device)
    k_unp(ranked, out_vals, out_idx, int(total_out))
    if is_rect:
        cols_eff = min(int(k), scores.shape[1])
        return out_vals.view(bsz, cols_eff), out_idx.view(bsz, cols_eff)
    return out_vals, out_idx
