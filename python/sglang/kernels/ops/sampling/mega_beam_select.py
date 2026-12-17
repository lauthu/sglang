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
"""Trie-constrained beam selection in CuTe-DSL (`sampling.cutedsl_select_trie_beams`).

Stage 2 of Two-Stage MegaBeamSelection for 3-level SID trie-constrained beam search.
Scores dense child-mask tables (depths 0, 1, 2) or sparse CSR level-2 tables (up to
`codebook_size <= 16,384`, e.g. LHA `C=8192`) with fused Pass-1 radix histograms and
per-4096-candidate `mFlatTileMax` upper-bound summaries, delegates selection to the
shared `cutedsl_radix_topk` engine, and decodes winners with on-trie `-inf` fallback
tokens and in-place `req_to_token` decode-slot remapping.
"""

from __future__ import annotations

import functools
import math
from typing import Optional, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import msgspec
import torch
from cutlass import Boolean, Float32, Int16, Int32, Int64, Uint8, Uint32, const_expr
from quack.compile_utils import make_fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map

from sglang.kernels.ops.sampling.cutedsl_radix_topk import (
    RADIX_FLAT_TILE_SIZE,
    RADIX_HIST_BINS,
    RADIX_META_COLS,
    RadixWorkspaceState,
    atomic_max_relaxed_gpu_u32,
    finish_hist1_and_pick_bin1,
    fp32_to_sortable_u32,
    launch_radix_topk_from_hist1,
    shfl_bfly_max_16_u32,
    shfl_bfly_min_16_i32,
    shfl_bfly_sum_16_i32,
    shfl_idx_i32,
    shfl_up_add_scan_16_i32,
    shr_u32,
    smem_red_inc_u32,
    sortable_u32_to_fp32,
    stream_pool_key,
    unpack_cand_flat,
    unpack_cand_ukey,
    upload_desc_async,
)

_TORCH_TO_CUTE_DTYPE = {
    **torch2cute_dtype_map,
    torch.int16: Int16,
}

MAX_DENSE_CODEBOOK_SIZE = 16384
MAX_SPARSE_CODEBOOK_SIZE = 16384

# Sortable `u32` key for exact `-inf` fallback beams (`> 0` so `0` marks unused slots).
_NEG_INF_FALLBACK_UKEY = 0x007FFFFF

# Descriptor `mDesc [num_groups, _TRIE_DESC_COLS]` int64 layout.
_DESC_LEAD_ROW = 0
_DESC_TAIL_START = 1
_DESC_ROW0 = 2
_DESC_OUT0 = 3
_DESC_WIDTH = 4
_DESC_KV_START = 5
_DESC_CAND_BASE = 6
_DESC_FMAX_BASE = 7
_TRIE_DESC_COLS = 8


class CuteTrieSelection(msgspec.Struct):
    """Batched trie selection outputs across groups."""

    tokens: torch.Tensor
    parent_idx: torch.Tensor
    cum_logprobs: torch.Tensor
    prefix_codes: Optional[torch.Tensor]
    old_kv: Optional[torch.Tensor]
    new_kv: Optional[torch.Tensor]
    offsets: list[int]
    row_offsets: list[int]


class _TriePlan(msgspec.Struct, frozen=True):
    num_groups: int
    is_sparse: bool
    use_tile_max: bool
    row_stride: int
    eff_kv_len: int
    num_row_tiles: int
    max_len_g: int
    max_k_g: int
    total_rows: int
    total_beams: int
    total_cands: int
    total_fmax: int
    offsets: list[int]
    row_offsets: list[int]
    desc: torch.Tensor
    rdesc: torch.Tensor
    masks_u8: torch.Tensor
    csr_keys: torch.Tensor
    csr_offsets: torch.Tensor
    csr_values: torch.Tensor


class _TrieKeysAndHist1Kernel:
    def __init__(
        self,
        depth: int,
        has_kv_remap: bool,
        is_sparse: bool,
        row_stride: int,
        use_tile_max: bool,
    ):
        self.depth = int(depth)
        self.has_kv_remap = bool(has_kv_remap)
        self.is_sparse = bool(is_sparse)
        self.row_stride = int(row_stride)
        self.use_tile_max = bool(use_tile_max)

    @cute.kernel
    def kernel(
        self,
        mLeadLogits: cute.Tensor,
        mTailLogits: cute.Tensor,
        mLeadNorm: cute.Tensor,
        mTailNorm: cute.Tensor,
        mDesc: cute.Tensor,
        mCum: cute.Tensor,
        mPref: cute.Tensor,
        mMasks: cute.Tensor,
        mCsrKeys: cute.Tensor,
        mCsrOffsets: cute.Tensor,
        mCsrValues: cute.Tensor,
        mKeys: cute.Tensor,
        mCandCode: cute.Tensor,
        mFb: cute.Tensor,
        mFlatTileMax: cute.Tensor,
        mOldKv: cute.Tensor,
        mReqToToken: cute.Tensor,
        mKvRows: cute.Tensor,
        mHist1: cute.Tensor,
        mMeta: cute.Tensor,
        codebook_size: Int32,
        num_row_tiles: Int32,
        kv_len: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, pid_r, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane = tid % 32

        smem = cutlass.memory.SmemAllocator()
        sHist = smem.allocate_tensor(Int32, cute.make_layout(2112), byte_alignment=16)
        for z in cutlass.range_constexpr(8):
            sHist[z * 256 + tid] = Int32(0)
        cute.arch.sync_threads()

        lead_r = Int32(mDesc[g, _DESC_LEAD_ROW])
        tail_s = Int32(mDesc[g, _DESC_TAIL_START])
        row0 = Int32(mDesc[g, _DESC_ROW0])
        width = Int32(mDesc[g, _DESC_WIDTH])
        kv_base = Int32(mDesc[g, _DESC_KV_START])
        cand_base = mDesc[g, _DESC_CAND_BASE]
        fmax_base = mDesc[g, _DESC_FMAX_BASE]

        num_rows = Int32(1) if const_expr(self.depth == 0) else width
        r_my = pid_r * Int32(16) + (tid // 16)
        t_in_r = tid % 16
        in_row = r_my < num_rows
        g_row = row0 + r_my

        if const_expr(self.has_kv_remap):
            if in_row & (t_in_r == 0):
                slot_row = mKvRows[g_row]
                kv_i = Int32(0)
                while kv_i < kv_len:
                    mOldKv[g_row, kv_i] = mReqToToken[slot_row, kv_base + kv_i]
                    kv_i = kv_i + Int32(1)

        is_leader = r_my == Int32(0)
        # Both select operands can be loaded. A leader index can exceed
        # the shorter tail buffer when non-beam requests share the batch.
        src_idx = Int32(cutlass.select_(is_leader, Int32(0), tail_s + r_my - Int32(1)))
        rmax = Float32(0.0)
        row_lse = Float32(0.0)
        cum_r = Float32(0.0)
        if in_row:
            rmax = Float32(
                cutlass.select_(
                    is_leader,
                    Float32(mLeadNorm[lead_r, 0]),
                    Float32(mTailNorm[src_idx, 0]),
                )
            )
            row_lse = Float32(
                cutlass.select_(
                    is_leader,
                    Float32(mLeadNorm[lead_r, 1]),
                    Float32(mTailNorm[src_idx, 1]),
                )
            )
            cum_r = mCum[g_row]

        row_slots = min(width, codebook_size)
        leader15 = (lane & Int32(16)) + Int32(15)

        if const_expr(self.is_sparse):
            num_keys = Int64(mCsrKeys.shape[0])
            st = Int64(0)
            ed = Int64(0)
            if in_row:
                ab_key = mPref[g_row, 0] * Int64(codebook_size) + mPref[g_row, 1]
                lo = Int64(0)
                hi = num_keys
                while lo < hi:
                    mid = (lo + hi) // Int64(2)
                    if Int64(mCsrKeys[mid]) < ab_key:
                        lo = mid + Int64(1)
                    else:
                        hi = mid
                safe_i = min(lo, num_keys - Int64(1))
                if (lo < num_keys) & (Int64(mCsrKeys[safe_i]) == ab_key):
                    st = Int64(mCsrOffsets[safe_i])
                    ed = Int64(mCsrOffsets[safe_i + Int64(1)])
            n_ch = Int32(ed - st)
            first_ch = (
                Int32(mCsrValues[st]) if (in_row & (n_ch > Int32(0))) else Int32(0)
            )
            if in_row & (t_in_r == 0):
                mFb[g_row] = first_ch

            S_STRIDE = const_expr(self.row_stride)
            my_u = Int32(0)
            pos_c = t_in_r
            while pos_c < Int32(S_STRIDE):
                if in_row & (pos_c < n_ch):
                    cur_c = Int32(mCsrValues[st + Int64(pos_c)])
                    prev_c = Int32(mCsrValues[st + Int64(max(pos_c - 1, 0))])
                    if (pos_c == 0) | (cur_c != prev_c):
                        my_u = my_u + Int32(1)
                pos_c = pos_c + Int32(16)
            dead_need = max(row_slots - shfl_bfly_sum_16_i32(my_u), Int32(0))
            dead_prior = Int32(0)

            base_s = Int32(0)
            while base_s < Int32(S_STRIDE):
                slot_p = base_s + t_in_r
                in_s = in_row & (slot_p < Int32(S_STRIDE))
                is_u = Boolean(False)
                ch_code = first_ch
                if in_s & (slot_p < n_ch):
                    ch_code = Int32(mCsrValues[st + Int64(slot_p)])
                    prev_c = Int32(mCsrValues[st + Int64(max(slot_p - 1, 0))])
                    is_u = (slot_p == 0) | (ch_code != prev_c)

                d_int = Int32(cutlass.select_(in_s & (not is_u), Int32(1), Int32(0)))
                d_pref = shfl_up_add_scan_16_i32(d_int)
                dead_rank = dead_prior + (d_pref - d_int)
                dead_prior = dead_prior + shfl_idx_i32(d_pref, leader15)

                uk_step = Uint32(0)
                if in_s:
                    uk = Uint32(0)
                    if is_u:
                        z_val = Float32(
                            cutlass.select_(
                                is_leader,
                                Float32(mLeadLogits[lead_r, ch_code]),
                                Float32(mTailLogits[src_idx, ch_code]),
                            )
                        )
                        sc = Float32(
                            cutlass.select_(
                                cum_r == Float32(-math.inf),
                                Float32(-math.inf),
                                cum_r + ((z_val - rmax) - row_lse),
                            )
                        )
                        uk = fp32_to_sortable_u32(sc)
                        if z_val == Float32(-math.inf):
                            ch_code = first_ch
                    elif dead_rank < dead_need:
                        uk = Uint32(_NEG_INF_FALLBACK_UKEY)
                        ch_code = first_ch
                    uk_step = uk
                    out_off = cand_base + Int64(r_my) * Int64(S_STRIDE) + Int64(slot_p)
                    mKeys[out_off] = Int32(uk)
                    mCandCode[out_off] = ch_code
                    if uk != Uint32(0):
                        smem_red_inc_u32(
                            sHist.iterator,
                            Int32(shr_u32(uk, Int32(21))),
                            Boolean(True),
                        )
                if const_expr(self.use_tile_max):
                    hw_max = shfl_bfly_max_16_u32(uk_step)
                    if in_row & (t_in_r == 0) & (hw_max != Uint32(0)):
                        atomic_max_relaxed_gpu_u32(
                            mFlatTileMax.iterator,
                            fmax_base
                            + (
                                (Int64(r_my) * Int64(S_STRIDE) + Int64(base_s))
                                >> Int64(12)
                            ),
                            hw_max,
                        )
                base_s = base_s + Int32(16)
        else:
            flat_pref = Int64(0)
            if in_row:
                for d_i in cutlass.range_constexpr(self.depth):
                    flat_pref = flat_pref * Int64(codebook_size) + mPref[g_row, d_i]

            my_v = Int32(0)
            my_min = codebook_size
            c_idx = t_in_r
            while c_idx < codebook_size:
                if in_row & (mMasks[flat_pref, c_idx] != Uint8(0)):
                    my_v = my_v + Int32(1)
                    my_min = min(my_min, c_idx)
                c_idx = c_idx + Int32(16)

            tot_v = shfl_bfly_sum_16_i32(my_v)
            min_v = shfl_bfly_min_16_i32(my_min)
            if in_row & (t_in_r == 0):
                mFb[g_row] = Int32(cutlass.select_(tot_v > 0, min_v, Int32(0)))

            dead_need = max(row_slots - tot_v, Int32(0))
            dead_prior = Int32(0)

            c_base = Int32(0)
            while c_base < codebook_size:
                col = c_base + t_in_r
                in_c = in_row & (col < codebook_size)
                is_v = (mMasks[flat_pref, col] != Uint8(0)) if in_c else Boolean(False)
                d_int = Int32(cutlass.select_(in_c & (not is_v), Int32(1), Int32(0)))
                d_pref = shfl_up_add_scan_16_i32(d_int)
                dead_rank = dead_prior + (d_pref - d_int)
                dead_prior = dead_prior + shfl_idx_i32(d_pref, leader15)

                uk_step = Uint32(0)
                if in_c:
                    uk = Uint32(0)
                    if is_v:
                        z_val = Float32(
                            cutlass.select_(
                                is_leader,
                                Float32(mLeadLogits[lead_r, col]),
                                Float32(mTailLogits[src_idx, col]),
                            )
                        )
                        # The root has one parent. Rank raw logits first, as
                        # normalizing can round distinct logits to the same score.
                        sc = z_val
                        if const_expr(self.depth > 0):
                            sc = Float32(
                                cutlass.select_(
                                    cum_r == Float32(-math.inf),
                                    Float32(-math.inf),
                                    cum_r + ((z_val - rmax) - row_lse),
                                )
                            )
                        uk = fp32_to_sortable_u32(sc)
                    elif dead_rank < dead_need:
                        uk = Uint32(_NEG_INF_FALLBACK_UKEY)
                    uk_step = uk
                    mKeys[
                        cand_base + Int64(r_my) * Int64(codebook_size) + Int64(col)
                    ] = Int32(uk)
                    if uk != Uint32(0):
                        smem_red_inc_u32(
                            sHist.iterator,
                            Int32(shr_u32(uk, Int32(21))),
                            Boolean(True),
                        )
                if const_expr(self.use_tile_max):
                    hw_max = shfl_bfly_max_16_u32(uk_step)
                    if in_row & (t_in_r == 0) & (hw_max != Uint32(0)):
                        atomic_max_relaxed_gpu_u32(
                            mFlatTileMax.iterator,
                            fmax_base
                            + (
                                (Int64(r_my) * Int64(codebook_size) + Int64(c_base))
                                >> Int64(12)
                            ),
                            hw_max,
                        )
                c_base = c_base + Int32(16)

        eff_stride = (
            Int32(const_expr(self.row_stride))
            if const_expr(self.is_sparse)
            else codebook_size
        )
        target = min(width, num_rows * eff_stride)
        finish_hist1_and_pick_bin1(
            sHist, mHist1, mMeta, g, num_row_tiles, target, tid, warp_id, lane
        )

    @cute.jit
    def __call__(
        self,
        mLeadLogits,
        mTailLogits,
        mLeadNorm,
        mTailNorm,
        mDesc,
        mCum,
        mPref,
        mMasks,
        mCsrKeys,
        mCsrOffsets,
        mCsrValues,
        mKeys,
        mCandCode,
        mFb,
        mFlatTileMax,
        mOldKv,
        mReqToToken,
        mKvRows,
        mHist1,
        mMeta,
        codebook_size: Int32,
        num_row_tiles: Int32,
        kv_len: Int32,
        stream: cuda.CUstream,
    ):
        G = mDesc.shape[0]
        self.kernel(
            mLeadLogits,
            mTailLogits,
            mLeadNorm,
            mTailNorm,
            mDesc,
            mCum,
            mPref,
            mMasks,
            mCsrKeys,
            mCsrOffsets,
            mCsrValues,
            mKeys,
            mCandCode,
            mFb,
            mFlatTileMax,
            mOldKv,
            mReqToToken,
            mKvRows,
            mHist1,
            mMeta,
            codebook_size,
            num_row_tiles,
            kv_len,
        ).launch(
            grid=[G, num_row_tiles, 1],
            block=[256, 1, 1],
            smem=2112 * 4 + 128,
            stream=stream,
        )


class _TrieDecodeWinnersKernel:
    def __init__(self, depth: int, is_final: bool, has_kv_remap: bool, is_sparse: bool):
        self.depth = int(depth)
        self.is_final = bool(is_final)
        self.has_kv_remap = bool(has_kv_remap)
        self.is_sparse = bool(is_sparse)

    @cute.kernel
    def kernel(
        self,
        mRanked: cute.Tensor,
        mCandCode: cute.Tensor,
        mDesc: cute.Tensor,
        mLeadNorm: cute.Tensor,
        mCum: cute.Tensor,
        mPref: cute.Tensor,
        mMasks: cute.Tensor,
        mFb: cute.Tensor,
        mOutTok: cute.Tensor,
        mOutPar: cute.Tensor,
        mOutScr: cute.Tensor,
        mOutPrf: cute.Tensor,
        mOldKv: cute.Tensor,
        mNewKv: cute.Tensor,
        mReqToToken: cute.Tensor,
        mKvRows: cute.Tensor,
        codebook_size: Int32,
        row_stride: Int32,
        token_start: Int32,
        kv_len: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()

        row0 = Int32(mDesc[g, _DESC_ROW0])
        out0 = Int32(mDesc[g, _DESC_OUT0])
        width = Int32(mDesc[g, _DESC_WIDTH])
        kv_base = Int32(mDesc[g, _DESC_KV_START])
        cand_base = mDesc[g, _DESC_CAND_BASE]
        num_rows = Int32(1) if const_expr(self.depth == 0) else width
        target = min(width, num_rows * row_stride)

        pos = tid
        while pos < target:
            sk = mRanked[out0 + pos]
            w_uk = unpack_cand_ukey(sk)
            w_fl = unpack_cand_flat(sk)
            w_row = w_fl // row_stride
            w_col = w_fl % row_stride
            g_row = row0 + w_row

            final_code = w_col
            if const_expr(self.is_sparse):
                final_code = mCandCode[
                    cand_base + Int64(w_row) * Int64(row_stride) + Int64(w_col)
                ]
            elif w_uk == Uint32(_NEG_INF_FALLBACK_UKEY):
                w_pref = Int64(0)
                for d_i in cutlass.range_constexpr(self.depth):
                    w_pref = w_pref * Int64(codebook_size) + mPref[g_row, d_i]
                # A model can mask a valid child to -inf. Match the reference
                # fallback for that child as well as for trie padding. A dead
                # parent's cumulative score alone must not mask a valid child.
                if (mCum[g_row] != Float32(-math.inf)) | (
                    mMasks[w_pref, w_col] == Uint8(0)
                ):
                    final_code = mFb[g_row]

            out_idx = out0 + pos
            mOutTok[out_idx] = Int64(final_code + token_start)
            mOutPar[out_idx] = Int64(w_row)
            score = sortable_u32_to_fp32(w_uk)
            if const_expr(self.depth == 0):
                lead_r = Int32(mDesc[g, _DESC_LEAD_ROW])
                cum = mCum[row0]
                score = Float32(
                    cutlass.select_(
                        (cum == Float32(-math.inf)) | (score == Float32(-math.inf)),
                        Float32(-math.inf),
                        cum + ((score - mLeadNorm[lead_r, 0]) - mLeadNorm[lead_r, 1]),
                    )
                )
            mOutScr[out_idx] = score
            if const_expr(not self.is_final):
                for d_i in cutlass.range_constexpr(self.depth):
                    mOutPrf[out_idx, d_i] = mPref[g_row, d_i]
                mOutPrf[out_idx, self.depth] = Int64(final_code)
            if const_expr(self.has_kv_remap):
                slot_row = mKvRows[row0 + pos]
                kv_i = Int32(0)
                while kv_i < kv_len:
                    slot_val = mOldKv[g_row, kv_i]
                    mNewKv[out_idx, kv_i] = slot_val
                    mReqToToken[slot_row, kv_base + kv_i] = slot_val
                    kv_i = kv_i + Int32(1)
            pos = pos + Int32(256)

        if const_expr(self.depth == 0):
            if target < width:
                cute.arch.sync_threads()
                best_tok = mOutTok[out0]
                best_code = best_tok - Int64(token_start)
                p_idx = target + tid
                while p_idx < width:
                    mOutTok[out0 + p_idx] = best_tok
                    mOutPar[out0 + p_idx] = Int64(0)
                    mOutScr[out0 + p_idx] = Float32(-math.inf)
                    if const_expr(not self.is_final):
                        mOutPrf[out0 + p_idx, 0] = best_code
                    p_idx = p_idx + Int32(256)

    @cute.jit
    def __call__(
        self,
        mRanked,
        mCandCode,
        mDesc,
        mLeadNorm,
        mCum,
        mPref,
        mMasks,
        mFb,
        mOutTok,
        mOutPar,
        mOutScr,
        mOutPrf,
        mOldKv,
        mNewKv,
        mReqToToken,
        mKvRows,
        codebook_size: Int32,
        row_stride: Int32,
        token_start: Int32,
        kv_len: Int32,
        stream: cuda.CUstream,
    ):
        G = mDesc.shape[0]
        self.kernel(
            mRanked,
            mCandCode,
            mDesc,
            mLeadNorm,
            mCum,
            mPref,
            mMasks,
            mFb,
            mOutTok,
            mOutPar,
            mOutScr,
            mOutPrf,
            mOldKv,
            mNewKv,
            mReqToToken,
            mKvRows,
            codebook_size,
            row_stride,
            token_start,
            kv_len,
        ).launch(grid=[G, 1, 1], block=[256, 1, 1], stream=stream)


@functools.cache
def _compile_trie_bookends(
    logits_dtype: torch.dtype,
    csr_key_dtype: torch.dtype,
    csr_off_dtype: torch.dtype,
    csr_val_dtype: torch.dtype,
    depth: int,
    is_final: bool,
    has_kv_remap: bool,
    is_sparse: bool,
    row_stride: int,
    use_tile_max: bool,
):
    c_logits_ty = _TORCH_TO_CUTE_DTYPE[logits_dtype]
    c_ckey_ty = _TORCH_TO_CUTE_DTYPE[csr_key_dtype]
    c_coff_ty = _TORCH_TO_CUTE_DTYPE[csr_off_dtype]
    c_cval_ty = _TORCH_TO_CUTE_DTYPE[csr_val_dtype]
    s_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    def sym2d(ty):
        return make_fake_tensor(
            ty, (cute.sym_int(), cute.sym_int()), leading_dim=1, divisibility=1
        )

    def sym1d(ty):
        return make_fake_tensor(ty, (cute.sym_int(),), leading_dim=0, divisibility=1)

    f_desc = make_fake_tensor(
        Int64, (cute.sym_int(), _TRIE_DESC_COLS), leading_dim=1, divisibility=1
    )
    f_hist = make_fake_tensor(
        Int32, (cute.sym_int(), RADIX_HIST_BINS), leading_dim=1, divisibility=1
    )
    f_meta = make_fake_tensor(
        Int32, (cute.sym_int(), RADIX_META_COLS), leading_dim=1, divisibility=1
    )
    prf_in_cols = max(depth, 1)
    prf_out_cols = 1 if is_final else (depth + 1)

    k1 = cute.compile(
        _TrieKeysAndHist1Kernel(
            depth, has_kv_remap, is_sparse, row_stride, use_tile_max
        ),
        sym2d(c_logits_ty),
        sym2d(c_logits_ty),
        make_fake_tensor(Float32, (cute.sym_int(), 2), leading_dim=1, divisibility=1),
        make_fake_tensor(Float32, (cute.sym_int(), 2), leading_dim=1, divisibility=1),
        f_desc,
        sym1d(Float32),
        make_fake_tensor(
            Int64, (cute.sym_int(), prf_in_cols), leading_dim=1, divisibility=1
        ),
        sym2d(Uint8),
        sym1d(c_ckey_ty),
        sym1d(c_coff_ty),
        sym1d(c_cval_ty),
        sym1d(Int32),
        sym1d(Int32),
        sym1d(Int32),
        sym1d(Int32),
        sym2d(Int32),
        sym2d(Int32),
        sym1d(Int64),
        f_hist,
        f_meta,
        Int32(0),
        Int32(0),
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    k_dec = cute.compile(
        _TrieDecodeWinnersKernel(depth, is_final, has_kv_remap, is_sparse),
        sym1d(Int64),
        sym1d(Int32),
        f_desc,
        make_fake_tensor(Float32, (cute.sym_int(), 2), leading_dim=1, divisibility=1),
        sym1d(Float32),
        make_fake_tensor(
            Int64, (cute.sym_int(), prf_in_cols), leading_dim=1, divisibility=1
        ),
        sym2d(Uint8),
        sym1d(Int32),
        sym1d(Int64),
        sym1d(Int64),
        sym1d(Float32),
        make_fake_tensor(
            Int64, (cute.sym_int(), prf_out_cols), leading_dim=1, divisibility=1
        ),
        sym2d(Int32),
        sym2d(Int32),
        sym2d(Int32),
        sym1d(Int64),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    return k1, k_dec


class TrieWorkspacePool:
    def __init__(self, device: torch.device, *, static_descriptors: bool = False):
        self._static_descriptors = static_descriptors
        self._descriptors = None
        self.device = device
        self.radix = RadixWorkspaceState(device)
        self.dummy_u8 = torch.zeros((1, 1), dtype=torch.uint8, device=device)
        self.dummy_i32_2d = torch.zeros((1, 1), dtype=torch.int32, device=device)
        self.dummy_i64_2d = torch.zeros((1, 1), dtype=torch.int64, device=device)

    def upload_descriptors(
        self, rows: list[list[int]], radix_rows: list[list[int]], total_flat_tiles: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Packed graphs use fixed row offsets. Upload them once during
        # warmup so replay never reads transient pinned host memory.
        if self._descriptors is not None:
            assert (rows, radix_rows) == self._descriptor_rows
            return self._descriptors
        self.radix.ensure(len(rows), total_flat_tiles)
        descriptors = (
            upload_desc_async(rows, self.device),
            self.radix.upload_radix_desc(radix_rows),
        )
        if self._static_descriptors:
            self._descriptor_rows = (rows, radix_rows)
            self._descriptors = descriptors
        return descriptors

    def update_kv_starts(self, starts: Sequence[int]) -> None:
        """Refresh prompt offsets on the replay stream without changing graph pointers."""
        rows, _ = self._descriptor_rows
        if all(
            row[_DESC_KV_START] == start
            for row, start in zip(rows, starts, strict=True)
        ):
            return
        for row, start in zip(rows, starts, strict=True):
            row[_DESC_KV_START] = start
        # A fresh pinned source stays valid until this asynchronous upload finishes.
        host = torch.tensor(rows, dtype=torch.int64, pin_memory=True)
        self._descriptors[0].copy_(host, non_blocking=True)


_POOLS: dict[tuple[int, int], TrieWorkspacePool] = {}


def _get_pool(device: torch.device) -> TrieWorkspacePool:
    key = stream_pool_key(device)
    pool = _POOLS.get(key)
    if pool is None:
        pool = TrieWorkspacePool(device)
        _POOLS[key] = pool
    return pool


def _trie_row_stride(codebook_size: int, max_children: Optional[int]) -> int:
    if max_children is None:
        return codebook_size
    # The CSR stores repeated codes. Its largest row can exceed the codebook.
    return max(32, 1 << max_children.bit_length())


def trie_decode_width_limit(
    codebook_size: int, max_children: Optional[int] = None
) -> int:
    """Largest width that fits both the row and flat candidate grids."""
    cap = MAX_DENSE_CODEBOOK_SIZE if max_children is None else MAX_SPARSE_CODEBOOK_SIZE
    if not 0 < codebook_size <= cap:
        return 0
    stride = _trie_row_stride(codebook_size, max_children)
    # grid.y is at most 65535. These bounds also keep local flat indices
    # within int32 and the smaller radix rank grid within its launch limits.
    return min(65535 * 16, (65535 * RADIX_FLAT_TILE_SIZE) // stride)


def _build_trie_plan(
    *,
    pool: TrieWorkspacePool,
    leader_rows: Sequence[int],
    tail_starts: Optional[Sequence[int]],
    beam_widths: Sequence[int],
    depth: int,
    codebook_size: int,
    child_masks: Optional[torch.Tensor],
    sparse_csr: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
    req_to_token: Optional[torch.Tensor],
    kv_starts: Optional[Sequence[int]],
    kv_len: int,
) -> _TriePlan:
    num_groups = len(beam_widths)
    assert num_groups > 0

    is_sparse = sparse_csr is not None and depth == 2
    if is_sparse:
        csr_keys, csr_offsets, csr_values, max_children = sparse_csr
        masks_u8 = pool.dummy_u8
    else:
        assert child_masks is not None
        max_children = None
        masks_u8 = child_masks.view(torch.uint8)
        csr_keys = pool.radix.dummy_i32_1d
        csr_offsets = pool.radix.dummy_i32_1d
        csr_values = pool.radix.dummy_i32_1d

    row_stride = _trie_row_stride(codebook_size, max_children)
    limit = trie_decode_width_limit(codebook_size, max_children)
    if limit == 0 or (depth > 0 and max(beam_widths) > limit):
        raise ValueError("Trie selection exceeds the supported CUDA grid or codebook")

    # Half-warp 16-lane `mFlatTileMax` reduction stays within one 4096-candidate tile
    # iff `row_stride` is a multiple of 16; unaligned strides scan without tile skip.
    use_tile_max = (row_stride & 15) == 0

    rows_per_group = [1 if depth == 0 else int(w) for w in beam_widths]
    row_offsets = [0]
    offsets = [0]
    cand_offsets = [0]
    fmax_offsets = [0]
    radix_desc_rows = []
    max_len_g = 1
    max_k_g = 1
    for r_cnt, w in zip(rows_per_group, beam_widths):
        w_i = int(w)
        n_cand_g = r_cnt * row_stride
        target_g = min(w_i, n_cand_g)
        radix_desc_rows.append(
            [cand_offsets[-1], n_cand_g, target_g, offsets[-1], fmax_offsets[-1]]
        )
        row_offsets.append(row_offsets[-1] + r_cnt)
        offsets.append(offsets[-1] + w_i)
        cand_offsets.append(cand_offsets[-1] + n_cand_g)
        fmax_offsets.append(
            fmax_offsets[-1]
            + max((n_cand_g + RADIX_FLAT_TILE_SIZE - 1) // RADIX_FLAT_TILE_SIZE, 1)
        )
        max_len_g = max(max_len_g, n_cand_g)
        max_k_g = max(max_k_g, target_g)

    total_fmax = max(fmax_offsets[-1], 1)
    t_starts = tail_starts if tail_starts is not None else [0] * num_groups
    k_starts = kv_starts if kv_starts is not None else [0] * num_groups
    desc_rows = [
        [
            int(leader_rows[g]),
            int(t_starts[g]),
            row_offsets[g],
            offsets[g],
            int(beam_widths[g]),
            int(k_starts[g]),
            cand_offsets[g],
            fmax_offsets[g],
        ]
        for g in range(num_groups)
    ]
    desc, rdesc = pool.upload_descriptors(
        desc_rows, radix_desc_rows, total_fmax if use_tile_max else 1
    )
    return _TriePlan(
        num_groups=num_groups,
        is_sparse=is_sparse,
        use_tile_max=use_tile_max,
        row_stride=row_stride,
        eff_kv_len=kv_len if req_to_token is not None and kv_len > 0 else 0,
        num_row_tiles=(max(rows_per_group) + 15) // 16,
        max_len_g=max_len_g,
        max_k_g=max_k_g,
        total_rows=row_offsets[-1],
        total_beams=offsets[-1],
        total_cands=max(cand_offsets[-1], 1),
        total_fmax=total_fmax,
        offsets=offsets,
        row_offsets=row_offsets,
        desc=desc,
        rdesc=rdesc,
        masks_u8=masks_u8,
        csr_keys=csr_keys,
        csr_offsets=csr_offsets,
        csr_values=csr_values,
    )


def cutedsl_select_trie_beams(
    *,
    leader_logits: torch.Tensor,
    leader_normalizer: torch.Tensor,
    leader_rows: Sequence[int],
    tail_logits: Optional[torch.Tensor] = None,
    tail_normalizer: Optional[torch.Tensor] = None,
    tail_starts: Optional[Sequence[int]] = None,
    beam_widths: Sequence[int],
    cum_logprobs: torch.Tensor,
    prefix_codes: torch.Tensor,
    depth: int,
    codebook_size: int,
    token_start: int,
    final: bool,
    child_masks: Optional[torch.Tensor] = None,
    sparse_csr: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
    req_to_token: Optional[torch.Tensor] = None,
    kv_rows: Optional[torch.Tensor] = None,
    kv_starts: Optional[Sequence[int]] = None,
    kv_len: int = 0,
    workspace: Optional[TrieWorkspacePool] = None,
) -> CuteTrieSelection:
    """CuTe-DSL multi-group trie-constrained beam selection."""
    device = leader_logits.device
    pool = workspace if workspace is not None else _get_pool(device)
    plan = _build_trie_plan(
        pool=pool,
        leader_rows=leader_rows,
        tail_starts=tail_starts,
        beam_widths=beam_widths,
        depth=depth,
        codebook_size=codebook_size,
        child_masks=child_masks,
        sparse_csr=sparse_csr,
        req_to_token=req_to_token,
        kv_starts=kv_starts,
        kv_len=kv_len,
    )

    keys_buf = torch.empty(plan.total_cands, dtype=torch.int32, device=device)
    cand_code = (
        torch.empty(plan.total_cands, dtype=torch.int32, device=device)
        if plan.is_sparse
        else pool.radix.dummy_i32_1d
    )
    fallback = torch.empty(max(plan.total_rows, 1), dtype=torch.int32, device=device)
    out_tokens = torch.empty(plan.total_beams, dtype=torch.int64, device=device)
    out_parents = torch.empty(plan.total_beams, dtype=torch.int64, device=device)
    out_scores = torch.empty(plan.total_beams, dtype=torch.float32, device=device)
    out_prefix = (
        None
        if final
        else torch.empty(
            (plan.total_beams, depth + 1), dtype=torch.int64, device=device
        )
    )
    old_kv, new_kv = None, None
    if plan.eff_kv_len > 0:
        assert kv_rows is not None
        old_kv = torch.empty(
            (plan.total_rows, plan.eff_kv_len), dtype=torch.int32, device=device
        )
        new_kv = torch.empty(
            (plan.total_beams, plan.eff_kv_len), dtype=torch.int32, device=device
        )

    has_tail = tail_logits is not None and tail_logits.shape[0] > 0
    t_logits = tail_logits if has_tail else leader_logits
    t_norm = (
        tail_normalizer
        if has_tail and tail_normalizer is not None
        else leader_normalizer
    )
    pref_in = prefix_codes.contiguous() if depth > 0 else pool.dummy_i64_2d
    pref_out = out_prefix if out_prefix is not None else pool.dummy_i64_2d
    old_kv_arg = old_kv if old_kv is not None else pool.dummy_i32_2d
    new_kv_arg = new_kv if new_kv is not None else pool.dummy_i32_2d
    req_tok_arg = req_to_token if plan.eff_kv_len > 0 else pool.dummy_i32_2d
    kv_rows_arg = (
        kv_rows.contiguous().view(-1)
        if plan.eff_kv_len > 0
        else pool.radix.dummy_i64_1d
    )

    has_kv_remap = plan.eff_kv_len > 0
    k1, k_dec = _compile_trie_bookends(
        leader_logits.dtype,
        plan.csr_keys.dtype,
        plan.csr_offsets.dtype,
        plan.csr_values.dtype,
        depth,
        final,
        has_kv_remap,
        plan.is_sparse,
        plan.row_stride,
        plan.use_tile_max,
    )
    fmax_arg = (
        pool.radix.flat_tmax[: plan.total_fmax]
        if plan.use_tile_max
        else pool.radix.dummy_i32_1d
    )
    leader_norm = leader_normalizer.float().contiguous()
    cum_flat = cum_logprobs.contiguous().view(-1)
    k1(
        leader_logits.contiguous() if leader_logits.stride(-1) != 1 else leader_logits,
        t_logits.contiguous() if t_logits.stride(-1) != 1 else t_logits,
        leader_norm,
        t_norm.float().contiguous(),
        plan.desc,
        cum_flat,
        pref_in,
        plan.masks_u8,
        plan.csr_keys,
        plan.csr_offsets,
        plan.csr_values,
        keys_buf,
        cand_code,
        fallback,
        fmax_arg,
        old_kv_arg,
        req_tok_arg,
        kv_rows_arg,
        pool.radix.hist1[: plan.num_groups],
        pool.radix.meta[: plan.num_groups],
        int(codebook_size),
        int(plan.num_row_tiles),
        int(plan.eff_kv_len),
    )
    ranked = launch_radix_topk_from_hist1(
        keys_u32=keys_buf,
        radix_desc=plan.rdesc,
        state=pool.radix,
        num_groups=plan.num_groups,
        total_out_k=plan.total_beams,
        max_len_g=plan.max_len_g,
        max_k_g=plan.max_k_g,
        use_tile_max=plan.use_tile_max,
        total_flat_tiles=plan.total_fmax,
        skip_zero_key=True,
        sorted_output=True,
    )
    k_dec(
        ranked,
        cand_code,
        plan.desc,
        leader_norm,
        cum_flat,
        pref_in,
        plan.masks_u8,
        fallback,
        out_tokens,
        out_parents,
        out_scores,
        pref_out,
        old_kv_arg,
        new_kv_arg,
        req_tok_arg,
        kv_rows_arg,
        int(codebook_size),
        int(plan.row_stride),
        int(token_start),
        int(plan.eff_kv_len),
    )
    return CuteTrieSelection(
        tokens=out_tokens,
        parent_idx=out_parents,
        cum_logprobs=out_scores,
        prefix_codes=out_prefix,
        old_kv=old_kv,
        new_kv=new_kv,
        offsets=plan.offsets,
        row_offsets=plan.row_offsets,
    )
