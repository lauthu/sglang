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
"""Unconstrained vocabulary beam selection in CuTe-DSL (`sampling.cutedsl_select_vocab_beams`).

Stage 2 of Two-Stage MegaBeamSelection for non-trie beam search.
Borrowing MegaOps's data-tile metadata decoupling (arXiv:2611.16248), Stage 1
emits per-128-column `tile_max` alongside BF16 logits and online LSE. Stage 2:
1. Phase A: Scores `[R_g, N_tiles]` tile upper bounds and invokes the shared
   `cutedsl_radix_topk` engine (`sorted_output=True` for tie-deterministic tile pruning)
   to prune down to the exact `<= K_g` highest-upper-bound tiles (`64-128 KB` out of
   `77.8-622 MB`).
2. Phase B: Expands only those `K_g * 128` candidates, invokes `cutedsl_radix_topk`
   (`sorted_output=True`) to obtain the sorted top-`K_g` candidates, partitions
   stop tokens vs. survivors (`joint_select` semantics), and remaps `req_to_token`
   KV decode slots in place.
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
from cutlass import Boolean, Float16, Float32, Int16, Int32, Int64, Uint32, const_expr
from quack.compile_utils import make_fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map

from sglang.kernels.ops.sampling.cutedsl_radix_topk import (
    RADIX_FLAT_TILE_SIZE,
    RADIX_HIST_BINS,
    RADIX_META_COLS,
    RadixWorkspaceState,
    finish_hist1_and_pick_bin1,
    fp32_to_sortable_u32,
    launch_radix_topk_from_hist1,
    shfl_up_add_scan_i32,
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
    torch.float16: Float16,
    torch.int16: Int16,
}

VOCAB_TILE_N = 128
MAX_VOCAB_BEAM_WIDTH = 2048

# Stage-2 vocab descriptor `mDesc [G, _VOCAB_DESC_COLS]` int64 layout.
_DESC_LEAD_ROW = 0
_DESC_TAIL_START = 1
_DESC_ROW0 = 2
_DESC_OUT0 = 3
_DESC_WIDTH = 4
_DESC_K_CAND = 5
_DESC_KV_START = 6
_DESC_TILE_KEY_BASE = 7
_DESC_SEL_TILE_BASE = 8
_DESC_TOK_CAND_BASE = 9
_DESC_CAND2W_BASE = 10
_DESC_STOP_START = 11
_DESC_STOP_LEN = 12
_VOCAB_DESC_COLS = 13


class CuteVocabSelection(msgspec.Struct):
    """Batched unconstrained vocabulary beam selection outputs across groups."""

    tokens: torch.Tensor
    parent_idx: torch.Tensor
    cum_logprobs: torch.Tensor
    num_survivors: Optional[torch.Tensor]
    fin_tokens: Optional[torch.Tensor]
    fin_parent_idx: Optional[torch.Tensor]
    fin_cum_logprobs: Optional[torch.Tensor]
    num_finished: Optional[torch.Tensor]
    old_kv: Optional[torch.Tensor]
    new_kv: Optional[torch.Tensor]
    offsets: list[int]
    cand_2w_offsets: list[int]
    row_offsets: list[int]


class _VocabPlan(msgspec.Struct, frozen=True):
    num_groups: int
    vocab_size: int
    n_tiles: int
    eff_kv_len: int
    has_any_stop: bool
    num_tile_blocks: int
    num_sel_blocks: int
    max_tile_len: int
    max_target_tiles: int
    max_tok_len: int
    max_kcand_g: int
    total_rows: int
    total_beams: int
    total_2w: int
    total_tile_keys: int
    total_sel_tiles: int
    total_tok_cands: int
    offsets: list[int]
    cand_2w_offsets: list[int]
    row_offsets: list[int]
    desc: torch.Tensor
    tile_rdesc: torch.Tensor
    tok_rdesc: torch.Tensor
    stop_ids_flat: torch.Tensor


# ===== Fallback Row-Stats Kernel (for prefill / unprojected dense logits) =====


class _VocabRowStatsKernel:
    @cute.kernel
    def kernel(
        self,
        mLogits: cute.Tensor,
        mStats: cute.Tensor,
        vocab_size: Int32,
        n_tiles: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane = tid % 32

        smem = cutlass.memory.SmemAllocator()
        sMax = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
        sSum = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)

        m_acc = Float32(-math.inf)
        s_acc = Float32(0.0)

        nt_base = Int32(0)
        while nt_base < n_tiles:
            nt = nt_base + warp_id
            t_max = Float32(-math.inf)
            t_sum = Float32(0.0)
            if nt < n_tiles:
                col0 = nt * Int32(VOCAB_TILE_N)
                for j in cutlass.range_constexpr(4):
                    col = col0 + Int32(j * 32) + lane
                    if col < vocab_size:
                        z = Float32(mLogits[row, col])
                        nm = cute.arch.fmax(t_max, z)
                        ms = Float32(
                            cutlass.select_(nm == Float32(-math.inf), Float32(0.0), nm)
                        )
                        t_sum = t_sum * cute.math.exp(
                            t_max - ms, fastmath=True
                        ) + cute.math.exp(z - ms, fastmath=True)
                        t_max = nm
                for sh in cutlass.range_constexpr(5):
                    om = cute.arch.shuffle_sync_bfly(t_max, offset=1 << sh)
                    os = cute.arch.shuffle_sync_bfly(t_sum, offset=1 << sh)
                    nm = cute.arch.fmax(t_max, om)
                    ms = Float32(
                        cutlass.select_(nm == Float32(-math.inf), Float32(0.0), nm)
                    )
                    t_sum = t_sum * cute.math.exp(
                        t_max - ms, fastmath=True
                    ) + os * cute.math.exp(om - ms, fastmath=True)
                    t_max = nm
                if lane == 0:
                    mStats[row, Int32(2) + nt] = t_max
                    nm_r = cute.arch.fmax(m_acc, t_max)
                    ms_r = Float32(
                        cutlass.select_(nm_r == Float32(-math.inf), Float32(0.0), nm_r)
                    )
                    s_acc = s_acc * cute.math.exp(
                        m_acc - ms_r, fastmath=True
                    ) + t_sum * cute.math.exp(t_max - ms_r, fastmath=True)
                    m_acc = nm_r
            nt_base = nt_base + Int32(8)

        if lane == 0:
            sMax[warp_id] = m_acc
            sSum[warp_id] = s_acc
        cute.arch.sync_threads()

        if warp_id == 0:
            wm = sMax[lane] if lane < Int32(8) else Float32(-math.inf)
            ws = sSum[lane] if lane < Int32(8) else Float32(0.0)
            for sh2 in cutlass.range_constexpr(3):
                om = cute.arch.shuffle_sync_bfly(wm, offset=1 << sh2)
                os = cute.arch.shuffle_sync_bfly(ws, offset=1 << sh2)
                nm = cute.arch.fmax(wm, om)
                ms = Float32(
                    cutlass.select_(nm == Float32(-math.inf), Float32(0.0), nm)
                )
                ws = ws * cute.math.exp(wm - ms, fastmath=True) + os * cute.math.exp(
                    om - ms, fastmath=True
                )
                wm = nm
            if lane == 0:
                mStats[row, 0] = wm
                mStats[row, 1] = Float32(
                    cutlass.select_(
                        wm == Float32(-math.inf),
                        Float32(0.0),
                        cute.math.log(ws, fastmath=True),
                    )
                )

    @cute.jit
    def __call__(
        self,
        mLogits: cute.Tensor,
        mStats: cute.Tensor,
        vocab_size: Int32,
        n_tiles: Int32,
        stream: cuda.CUstream,
    ):
        R = mStats.shape[0]
        self.kernel(mLogits, mStats, vocab_size, n_tiles).launch(
            grid=[R, 1, 1],
            block=[256, 1, 1],
            smem=128,
            stream=stream,
        )


@functools.cache
def _compiled_vocab_row_stats(logits_dtype: torch.dtype):
    c_ty = _TORCH_TO_CUTE_DTYPE[logits_dtype]
    f_logits = make_fake_tensor(
        c_ty, (cute.sym_int(), cute.sym_int()), leading_dim=1, divisibility=1
    )
    f_stats = make_fake_tensor(
        Float32, (cute.sym_int(), cute.sym_int()), leading_dim=1, divisibility=1
    )
    return cute.compile(
        _VocabRowStatsKernel(),
        f_logits,
        f_stats,
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def compute_vocab_row_stats(logits: torch.Tensor) -> torch.Tensor:
    """Single-pass `(row_max, row_lse, tile_max[0..n_tiles-1])` over `[R, V]`."""
    rows, vocab_size = logits.shape
    n_tiles = math.ceil(vocab_size / VOCAB_TILE_N)
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    stats = torch.empty((rows, 2 + n_tiles), dtype=torch.float32, device=logits.device)
    if rows > 0:
        _compiled_vocab_row_stats(logits.dtype)(
            logits, stats, int(vocab_size), int(n_tiles)
        )
    return stats


# ===== Stage-2 Vocab Kernels =====


@cute.jit
def _cumulative_score(z, row_max, row_log_sum, cum):
    return Float32(
        cutlass.select_(
            (cum == Float32(-math.inf)) | (z == Float32(-math.inf)),
            Float32(-math.inf),
            cum + ((z - row_max) - row_log_sum),
        )
    )


@cute.jit
def _rank_score(
    z,
    mLeadNorm,
    mTailNorm,
    mCum,
    lead_r,
    src_idx,
    row0,
    r_my,
    first_step: cutlass.Constexpr[bool],
):
    # Prefill has one parent. Normalize only after selection so FP32 rounding
    # cannot turn distinct logits into ties at the tile or token cutoff.
    score = z
    if const_expr(not first_step):
        is_leader = r_my == Int32(0)
        row_max = Float32(
            cutlass.select_(is_leader, mLeadNorm[lead_r, 0], mTailNorm[src_idx, 0])
        )
        row_log_sum = Float32(
            cutlass.select_(is_leader, mLeadNorm[lead_r, 1], mTailNorm[src_idx, 1])
        )
        score = _cumulative_score(z, row_max, row_log_sum, mCum[row0 + r_my])
    return score


class _TileKeysHist1Kernel:
    def __init__(self, first_step: bool, has_kv_remap: bool):
        self.first_step = bool(first_step)
        self.has_kv_remap = bool(has_kv_remap)

    @cute.kernel
    def kernel(
        self,
        mLeadNorm: cute.Tensor,
        mTailNorm: cute.Tensor,
        mDesc: cute.Tensor,
        mCum: cute.Tensor,
        mTileKeys: cute.Tensor,
        mOldKv: cute.Tensor,
        mReqToToken: cute.Tensor,
        mKvRows: cute.Tensor,
        mTileHist1: cute.Tensor,
        mTileMeta: cute.Tensor,
        n_tiles: Int32,
        num_tile_blocks: Int32,
        kv_len: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, pid, _ = cute.arch.block_idx()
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
        k_cand = Int32(mDesc[g, _DESC_K_CAND])
        kv_base = Int32(mDesc[g, _DESC_KV_START])
        tkey_base = mDesc[g, _DESC_TILE_KEY_BASE]

        num_rows = Int32(1) if const_expr(self.first_step) else width
        # Snapshot parent KV decode slots before any write to `req_to_token` so
        # unreferenced orphan rows carry pre-remap slot IDs.
        if const_expr(self.has_kv_remap):
            if pid == Int32(0):
                r_snap = tid
                while r_snap < num_rows:
                    g_row = row0 + r_snap
                    slot_row = mKvRows[g_row]
                    kv_i = Int32(0)
                    while kv_i < kv_len:
                        mOldKv[g_row, kv_i] = mReqToToken[slot_row, kv_base + kv_i]
                        kv_i = kv_i + Int32(1)
                    r_snap = r_snap + Int32(256)

        total_tiles = num_rows * n_tiles
        t_base = pid * Int32(RADIX_FLAT_TILE_SIZE)

        for i in cutlass.range_constexpr(16):
            idx = t_base + Int32(i * 256) + tid
            if idx < total_tiles:
                r_my = idx // n_tiles
                nt = idx % n_tiles
                is_leader = r_my == Int32(0)
                # Both select operands can be loaded. A leader index can exceed
                # the shorter tail buffer when non-beam requests share the batch.
                src_idx = Int32(
                    cutlass.select_(is_leader, Int32(0), tail_s + r_my - Int32(1))
                )
                tmax = Float32(
                    cutlass.select_(
                        is_leader,
                        mLeadNorm[lead_r, Int32(2) + nt],
                        mTailNorm[src_idx, Int32(2) + nt],
                    )
                )
                sc = _rank_score(
                    tmax,
                    mLeadNorm,
                    mTailNorm,
                    mCum,
                    lead_r,
                    src_idx,
                    row0,
                    r_my,
                    self.first_step,
                )
                uk = fp32_to_sortable_u32(sc)
                mTileKeys[tkey_base + Int64(idx)] = Int32(uk)
                smem_red_inc_u32(
                    sHist.iterator, Int32(shr_u32(uk, Int32(21))), Boolean(True)
                )

        target = min(k_cand, total_tiles)
        finish_hist1_and_pick_bin1(
            sHist, mTileHist1, mTileMeta, g, num_tile_blocks, target, tid, warp_id, lane
        )

    @cute.jit
    def __call__(
        self,
        mLeadNorm,
        mTailNorm,
        mDesc,
        mCum,
        mTileKeys,
        mOldKv,
        mReqToToken,
        mKvRows,
        mTileHist1,
        mTileMeta,
        n_tiles: Int32,
        num_tile_blocks: Int32,
        kv_len: Int32,
        stream: cuda.CUstream,
    ):
        G = mDesc.shape[0]
        self.kernel(
            mLeadNorm,
            mTailNorm,
            mDesc,
            mCum,
            mTileKeys,
            mOldKv,
            mReqToToken,
            mKvRows,
            mTileHist1,
            mTileMeta,
            n_tiles,
            num_tile_blocks,
            kv_len,
        ).launch(
            grid=[G, num_tile_blocks, 1],
            block=[256, 1, 1],
            smem=2112 * 4 + 128,
            stream=stream,
        )


class _TokExpandAndHist1Kernel:
    def __init__(self, first_step: bool):
        self.first_step = bool(first_step)

    @cute.kernel
    def kernel(
        self,
        mLeadLogits: cute.Tensor,
        mTailLogits: cute.Tensor,
        mLeadNorm: cute.Tensor,
        mTailNorm: cute.Tensor,
        mDesc: cute.Tensor,
        mCum: cute.Tensor,
        mSelTilesRanked: cute.Tensor,
        mTokKeys: cute.Tensor,
        mTokFlat: cute.Tensor,
        mTokHist1: cute.Tensor,
        mTokMeta: cute.Tensor,
        vocab_size: Int32,
        n_tiles: Int32,
        num_sel_blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, pid, _ = cute.arch.block_idx()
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
        k_cand = Int32(mDesc[g, _DESC_K_CAND])
        sel_base = Int32(mDesc[g, _DESC_SEL_TILE_BASE])
        tok_base = mDesc[g, _DESC_TOK_CAND_BASE]

        num_rows = Int32(1) if const_expr(self.first_step) else width
        target_tiles = min(k_cand, num_rows * n_tiles)

        sub_tile = tid // 128
        col_in_tile = tid % 128
        tile_start = pid * Int32(32)

        for step in cutlass.range_constexpr(16):
            t_idx = tile_start + Int32(step * 2) + sub_tile
            if t_idx < target_tiles:
                t_flat = unpack_cand_flat(mSelTilesRanked[sel_base + t_idx])
                r_my = t_flat // n_tiles
                nt = t_flat % n_tiles
                col = nt * Int32(VOCAB_TILE_N) + col_in_tile
                out_off = tok_base + Int64(t_idx * Int32(VOCAB_TILE_N) + col_in_tile)

                if col < vocab_size:
                    is_leader = r_my == Int32(0)
                    src_idx = Int32(
                        cutlass.select_(is_leader, Int32(0), tail_s + r_my - Int32(1))
                    )
                    z_val = Float32(
                        cutlass.select_(
                            is_leader,
                            Float32(mLeadLogits[lead_r, col]),
                            Float32(mTailLogits[src_idx, col]),
                        )
                    )
                    sc = _rank_score(
                        z_val,
                        mLeadNorm,
                        mTailNorm,
                        mCum,
                        lead_r,
                        src_idx,
                        row0,
                        r_my,
                        self.first_step,
                    )
                    # Reserve zero for padding (col >= vocab_size).
                    raw_uk = fp32_to_sortable_u32(sc)
                    uk = Uint32(cutlass.select_(raw_uk == Uint32(0), Uint32(1), raw_uk))
                    mTokKeys[out_off] = Int32(uk)
                    mTokFlat[out_off] = r_my * vocab_size + col
                    smem_red_inc_u32(
                        sHist.iterator, Int32(shr_u32(uk, Int32(21))), Boolean(True)
                    )
                else:
                    mTokKeys[out_off] = Int32(0)
                    mTokFlat[out_off] = Int32(0x7FFFFFFF)

        target = min(k_cand, num_rows * vocab_size)
        finish_hist1_and_pick_bin1(
            sHist, mTokHist1, mTokMeta, g, num_sel_blocks, target, tid, warp_id, lane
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
        mSelTilesRanked,
        mTokKeys,
        mTokFlat,
        mTokHist1,
        mTokMeta,
        vocab_size: Int32,
        n_tiles: Int32,
        num_sel_blocks: Int32,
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
            mSelTilesRanked,
            mTokKeys,
            mTokFlat,
            mTokHist1,
            mTokMeta,
            vocab_size,
            n_tiles,
            num_sel_blocks,
        ).launch(
            grid=[G, num_sel_blocks, 1],
            block=[256, 1, 1],
            smem=2112 * 4 + 128,
            stream=stream,
        )


class _VocabRouteWinnersKernel:
    def __init__(self, first_step: bool, has_kv_remap: bool, has_stop: bool):
        self.first_step = bool(first_step)
        self.has_kv_remap = bool(has_kv_remap)
        self.has_stop = bool(has_stop)

    @cute.jit
    def _decode_score(self, w_uk: Uint32, mLeadNorm, mCum, mDesc, g, row0) -> Float32:
        score = Float32(
            cutlass.select_(
                w_uk <= Uint32(1),
                Float32(-math.inf),
                sortable_u32_to_fp32(w_uk),
            )
        )
        if const_expr(self.first_step):
            lead_r = Int32(mDesc[g, _DESC_LEAD_ROW])
            score = _cumulative_score(
                score, mLeadNorm[lead_r, 0], mLeadNorm[lead_r, 1], mCum[row0]
            )
        return score

    @cute.kernel
    def kernel(
        self,
        mRanked: cute.Tensor,
        mDesc: cute.Tensor,
        mLeadNorm: cute.Tensor,
        mCum: cute.Tensor,
        mStopIds: cute.Tensor,
        mOutTok: cute.Tensor,
        mOutPar: cute.Tensor,
        mOutScr: cute.Tensor,
        mNumSurv: cute.Tensor,
        mFinTok: cute.Tensor,
        mFinPar: cute.Tensor,
        mFinScr: cute.Tensor,
        mNumFin: cute.Tensor,
        mOldKv: cute.Tensor,
        mNewKv: cute.Tensor,
        mReqToToken: cute.Tensor,
        mKvRows: cute.Tensor,
        vocab_size: Int32,
        kv_len: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane = tid % 32

        row0 = Int32(mDesc[g, _DESC_ROW0])
        out0 = Int32(mDesc[g, _DESC_OUT0])
        width = Int32(mDesc[g, _DESC_WIDTH])
        k_cand = Int32(mDesc[g, _DESC_K_CAND])
        kv_base = Int32(mDesc[g, _DESC_KV_START])
        c2w_base = Int32(mDesc[g, _DESC_CAND2W_BASE])
        num_rows = Int32(1) if const_expr(self.first_step) else width
        eff_k = min(k_cand, num_rows * vocab_size)

        if const_expr(not self.has_stop):
            pos = tid
            while pos < eff_k:
                sk = mRanked[c2w_base + pos]
                w_uk = unpack_cand_ukey(sk)
                w_fl = unpack_cand_flat(sk)
                w_par = w_fl // vocab_size
                w_tok = Int64(w_fl % vocab_size)
                out_idx = out0 + pos
                mOutTok[out_idx] = w_tok
                mOutPar[out_idx] = Int64(w_par)
                mOutScr[out_idx] = self._decode_score(
                    w_uk, mLeadNorm, mCum, mDesc, g, row0
                )
                if const_expr(self.has_kv_remap):
                    slot_row = mKvRows[row0 + pos]
                    g_row = row0 + w_par
                    kv_i = Int32(0)
                    while kv_i < kv_len:
                        slot_val = mOldKv[g_row, kv_i]
                        mNewKv[out_idx, kv_i] = slot_val
                        mReqToToken[slot_row, kv_base + kv_i] = slot_val
                        kv_i = kv_i + Int32(1)
                pos = pos + Int32(256)
        else:
            smem = cutlass.memory.SmemAllocator()
            sWarpNs = smem.allocate_tensor(
                Int32, cute.make_layout(8), byte_alignment=16
            )
            sWarpFin = smem.allocate_tensor(
                Int32, cute.make_layout(8), byte_alignment=16
            )

            stop_start = Int64(mDesc[g, _DESC_STOP_START])
            stop_len = Int64(mDesc[g, _DESC_STOP_LEN])
            surv_so_far = Int32(0)
            fin_so_far = Int32(0)

            base = Int32(0)
            while base < eff_k:
                pos = base + tid
                in_range = pos < eff_k
                w_tok = Int64(0)
                w_par = Int32(0)
                w_scr = Float32(0.0)
                is_stop = Boolean(False)

                if in_range:
                    sk = mRanked[c2w_base + pos]
                    w_uk = unpack_cand_ukey(sk)
                    w_fl = unpack_cand_flat(sk)
                    w_par = w_fl // vocab_size
                    w_tok = Int64(w_fl % vocab_size)
                    w_scr = self._decode_score(w_uk, mLeadNorm, mCum, mDesc, g, row0)

                    if stop_len > Int64(0):
                        lo = Int64(0)
                        hi = stop_len
                        while lo < hi:
                            mid = (lo + hi) // Int64(2)
                            if mStopIds[stop_start + mid] < w_tok:
                                lo = mid + Int64(1)
                            else:
                                hi = mid
                        safe_i = min(lo, stop_len - Int64(1))
                        is_stop = (lo < stop_len) & (
                            mStopIds[stop_start + safe_i] == w_tok
                        )

                ns_int = Int32(
                    cutlass.select_(in_range & (not is_stop), Int32(1), Int32(0))
                )
                ns_w_inc = shfl_up_add_scan_i32(ns_int)
                if lane == 31:
                    sWarpNs[warp_id] = ns_w_inc
                cute.arch.sync_threads()

                ns_before_chunk = Int32(0)
                chunk_ns_total = Int32(0)
                for w in cutlass.range_constexpr(8):
                    wv = sWarpNs[w]
                    if warp_id > Int32(w):
                        ns_before_chunk = ns_before_chunk + wv
                    chunk_ns_total = chunk_ns_total + wv
                ns_before = surv_so_far + ns_before_chunk + (ns_w_inc - ns_int)

                examined = in_range & (ns_before < width)
                is_surv = examined & (not is_stop)
                is_fin = examined & is_stop

                fin_int = Int32(cutlass.select_(is_fin, Int32(1), Int32(0)))
                fin_w_inc = shfl_up_add_scan_i32(fin_int)
                if lane == 31:
                    sWarpFin[warp_id] = fin_w_inc
                cute.arch.sync_threads()

                fin_before_chunk = Int32(0)
                chunk_fin_total = Int32(0)
                for w in cutlass.range_constexpr(8):
                    fw = sWarpFin[w]
                    if warp_id > Int32(w):
                        fin_before_chunk = fin_before_chunk + fw
                    chunk_fin_total = chunk_fin_total + fw
                fin_slot = fin_so_far + fin_before_chunk + (fin_w_inc - fin_int)

                if is_surv:
                    out_idx = out0 + ns_before
                    mOutTok[out_idx] = w_tok
                    mOutPar[out_idx] = Int64(w_par)
                    mOutScr[out_idx] = w_scr
                    if const_expr(self.has_kv_remap):
                        slot_row = mKvRows[row0 + ns_before]
                        g_row = row0 + w_par
                        kv_i = Int32(0)
                        while kv_i < kv_len:
                            slot_val = mOldKv[g_row, kv_i]
                            mNewKv[out_idx, kv_i] = slot_val
                            mReqToToken[slot_row, kv_base + kv_i] = slot_val
                            kv_i = kv_i + Int32(1)

                if is_fin:
                    f_idx = c2w_base + fin_slot
                    mFinTok[f_idx] = w_tok
                    mFinPar[f_idx] = Int64(w_par)
                    mFinScr[f_idx] = w_scr

                surv_so_far = min(surv_so_far + chunk_ns_total, width)
                fin_so_far = fin_so_far + chunk_fin_total
                cute.arch.sync_threads()
                base = base + Int32(256)

            z_s = surv_so_far + tid
            while z_s < width:
                out_idx = out0 + z_s
                mOutTok[out_idx] = Int64(0)
                mOutPar[out_idx] = Int64(0)
                mOutScr[out_idx] = Float32(0.0)
                if const_expr(self.has_kv_remap):
                    slot_row = mKvRows[row0 + z_s]
                    kv_i = Int32(0)
                    while kv_i < kv_len:
                        slot_val = mOldKv[row0, kv_i]
                        mNewKv[out_idx, kv_i] = slot_val
                        mReqToToken[slot_row, kv_base + kv_i] = slot_val
                        kv_i = kv_i + Int32(1)
                z_s = z_s + Int32(256)

            two_w = width * Int32(2)
            z_f = fin_so_far + tid
            while z_f < two_w:
                f_idx = c2w_base + z_f
                mFinTok[f_idx] = Int64(0)
                mFinPar[f_idx] = Int64(0)
                mFinScr[f_idx] = Float32(0.0)
                z_f = z_f + Int32(256)

            if tid == 0:
                mNumSurv[g] = Int64(surv_so_far)
                mNumFin[g] = Int64(fin_so_far)

    @cute.jit
    def __call__(
        self,
        mRanked,
        mDesc,
        mLeadNorm,
        mCum,
        mStopIds,
        mOutTok,
        mOutPar,
        mOutScr,
        mNumSurv,
        mFinTok,
        mFinPar,
        mFinScr,
        mNumFin,
        mOldKv,
        mNewKv,
        mReqToToken,
        mKvRows,
        vocab_size: Int32,
        kv_len: Int32,
        stream: cuda.CUstream,
    ):
        G = mDesc.shape[0]
        self.kernel(
            mRanked,
            mDesc,
            mLeadNorm,
            mCum,
            mStopIds,
            mOutTok,
            mOutPar,
            mOutScr,
            mNumSurv,
            mFinTok,
            mFinPar,
            mFinScr,
            mNumFin,
            mOldKv,
            mNewKv,
            mReqToToken,
            mKvRows,
            vocab_size,
            kv_len,
        ).launch(grid=[G, 1, 1], block=[256, 1, 1], smem=128, stream=stream)


@functools.cache
def _compile_vocab_bookends(
    logits_dtype: torch.dtype,
    first_step: bool,
    has_kv_remap: bool,
    has_stop: bool,
):
    c_logits_ty = _TORCH_TO_CUTE_DTYPE[logits_dtype]
    s_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    def sym2d(ty):
        return make_fake_tensor(
            ty, (cute.sym_int(), cute.sym_int()), leading_dim=1, divisibility=1
        )

    def sym1d(ty):
        return make_fake_tensor(ty, (cute.sym_int(),), leading_dim=0, divisibility=1)

    f_desc = make_fake_tensor(
        Int64, (cute.sym_int(), _VOCAB_DESC_COLS), leading_dim=1, divisibility=1
    )
    f_hist = make_fake_tensor(
        Int32, (cute.sym_int(), RADIX_HIST_BINS), leading_dim=1, divisibility=1
    )
    f_meta = make_fake_tensor(
        Int32, (cute.sym_int(), RADIX_META_COLS), leading_dim=1, divisibility=1
    )

    t1 = cute.compile(
        _TileKeysHist1Kernel(first_step, has_kv_remap),
        sym2d(Float32),
        sym2d(Float32),
        f_desc,
        sym1d(Float32),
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
    k1 = cute.compile(
        _TokExpandAndHist1Kernel(first_step),
        sym2d(c_logits_ty),
        sym2d(c_logits_ty),
        sym2d(Float32),
        sym2d(Float32),
        f_desc,
        sym1d(Float32),
        sym1d(Int64),
        sym1d(Int32),
        sym1d(Int32),
        f_hist,
        f_meta,
        Int32(0),
        Int32(0),
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    k_route = cute.compile(
        _VocabRouteWinnersKernel(first_step, has_kv_remap, has_stop),
        sym1d(Int64),
        f_desc,
        sym2d(Float32),
        sym1d(Float32),
        sym1d(Int64),
        sym1d(Int64),
        sym1d(Int64),
        sym1d(Float32),
        sym1d(Int64),
        sym1d(Int64),
        sym1d(Int64),
        sym1d(Float32),
        sym1d(Int64),
        sym2d(Int32),
        sym2d(Int32),
        sym2d(Int32),
        sym1d(Int64),
        Int32(0),
        Int32(0),
        s_stream,
        options="--enable-tvm-ffi",
    )
    return t1, k1, k_route


class VocabWorkspacePool:
    def __init__(self, device: torch.device):
        self.device = device
        self.tile_radix = RadixWorkspaceState(device)
        self.tok_radix = RadixWorkspaceState(device)
        self.dummy_i32_2d = torch.zeros((1, 1), dtype=torch.int32, device=device)
        self.dummy_f32_1d = torch.zeros((1,), dtype=torch.float32, device=device)

    def upload_desc(self, desc_rows: list[list[int]]) -> torch.Tensor:
        n = len(desc_rows)
        self.tile_radix.ensure(n)
        self.tok_radix.ensure(n)
        return upload_desc_async(desc_rows, self.device)


_VOCAB_POOLS: dict[tuple[int, int], VocabWorkspacePool] = {}


def _get_vocab_pool(device: torch.device) -> VocabWorkspacePool:
    key = stream_pool_key(device)
    pool = _VOCAB_POOLS.get(key)
    if pool is None:
        pool = VocabWorkspacePool(device)
        _VOCAB_POOLS[key] = pool
    return pool


def prepare_vocab_logits_and_stats(
    leader_logits: torch.Tensor,
    leader_normalizer: Optional[torch.Tensor],
    tail_logits: Optional[torch.Tensor],
    tail_normalizer: Optional[torch.Tensor],
    expect_norm_cols: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare row statistics once for a capture shared by several selection groups."""
    if expect_norm_cols is None:
        expect_norm_cols = 2 + math.ceil(leader_logits.shape[1] / VOCAB_TILE_N)
    if leader_logits.stride(-1) != 1:
        leader_logits = leader_logits.contiguous()
    if leader_normalizer is None or leader_normalizer.shape[1] != expect_norm_cols:
        leader_normalizer = compute_vocab_row_stats(leader_logits)
    else:
        leader_normalizer = leader_normalizer.float().contiguous()

    if tail_logits is not None and tail_logits.shape[0] > 0:
        if tail_logits.stride(-1) != 1:
            tail_logits = tail_logits.contiguous()
        if tail_normalizer is None or tail_normalizer.shape[1] != expect_norm_cols:
            tail_normalizer = compute_vocab_row_stats(tail_logits)
        else:
            tail_normalizer = tail_normalizer.float().contiguous()
        return leader_logits, leader_normalizer, tail_logits, tail_normalizer
    return leader_logits, leader_normalizer, leader_logits, leader_normalizer


def _build_vocab_plan(
    *,
    pool: VocabWorkspacePool,
    device: torch.device,
    vocab_size: int,
    n_tiles: int,
    leader_rows: Sequence[int],
    tail_starts: Optional[Sequence[int]],
    beam_widths: Sequence[int],
    first_step: bool,
    final: bool,
    stop_token_ids: Optional[Sequence[torch.Tensor]],
    req_to_token: Optional[torch.Tensor],
    kv_starts: Optional[Sequence[int]],
    kv_len: int,
) -> _VocabPlan:
    num_groups = len(beam_widths)
    assert num_groups > 0

    stop_lens: list[int] = []
    stop_starts: list[int] = []
    stop_pieces: list[torch.Tensor] = []
    s_cur = 0
    if not final and stop_token_ids is not None:
        for st in stop_token_ids:
            slen = int(st.numel())
            stop_starts.append(s_cur)
            stop_lens.append(slen)
            if slen > 0:
                if st.device == device and st.dtype == torch.int64:
                    stop_pieces.append(st.view(-1))
                elif st.is_cpu:
                    stop_pieces.append(
                        st.to(dtype=torch.int64)
                        .pin_memory()
                        .to(device=device, non_blocking=True)
                        .view(-1)
                    )
                else:
                    stop_pieces.append(
                        st.to(device=device, dtype=torch.int64, non_blocking=True).view(
                            -1
                        )
                    )
                s_cur += slen
    else:
        stop_starts = [0] * num_groups
        stop_lens = [0] * num_groups

    stop_ids_flat = (
        torch.cat(stop_pieces)
        if len(stop_pieces) > 1
        else (
            stop_pieces[0].contiguous()
            if len(stop_pieces) == 1
            else pool.tile_radix.dummy_i64_1d
        )
    )

    rows_per_group = [1 if first_step else int(w) for w in beam_widths]
    k_cands = [
        (
            (2 * int(beam_widths[g]))
            if (not final and stop_lens[g] > 0)
            else int(beam_widths[g])
        )
        for g in range(num_groups)
    ]

    row_offsets = [0]
    offsets = [0]
    cand_2w_offsets = [0]
    tile_key_offsets = [0]
    sel_tile_offsets = [0]
    tok_cand_offsets = [0]
    tile_rdesc_rows = []
    tok_rdesc_rows = []
    max_tile_len = 1
    max_target_tiles = 1
    max_tok_len = 1
    max_kcand_g = 1

    for r_cnt, w, kc in zip(rows_per_group, beam_widths, k_cands):
        w_i = int(w)
        t_tot = r_cnt * n_tiles
        t_sel = min(kc, t_tot)
        tok_slots = t_sel * VOCAB_TILE_N
        tok_target = min(kc, r_cnt * vocab_size)

        tile_rdesc_rows.append(
            [tile_key_offsets[-1], t_tot, t_sel, sel_tile_offsets[-1], 0]
        )
        tok_rdesc_rows.append(
            [tok_cand_offsets[-1], tok_slots, tok_target, cand_2w_offsets[-1], 0]
        )

        max_tile_len = max(max_tile_len, t_tot)
        max_target_tiles = max(max_target_tiles, t_sel)
        max_tok_len = max(max_tok_len, tok_slots)
        max_kcand_g = max(max_kcand_g, tok_target)

        row_offsets.append(row_offsets[-1] + r_cnt)
        offsets.append(offsets[-1] + w_i)
        cand_2w_offsets.append(cand_2w_offsets[-1] + 2 * w_i)
        tile_key_offsets.append(tile_key_offsets[-1] + t_tot)
        sel_tile_offsets.append(sel_tile_offsets[-1] + t_sel)
        tok_cand_offsets.append(tok_cand_offsets[-1] + tok_slots)

    t_starts = tail_starts if tail_starts is not None else [0] * num_groups
    k_starts = kv_starts if kv_starts is not None else [0] * num_groups
    desc_rows = [
        [
            int(leader_rows[g]),
            int(t_starts[g]),
            row_offsets[g],
            offsets[g],
            int(beam_widths[g]),
            k_cands[g],
            int(k_starts[g]),
            tile_key_offsets[g],
            sel_tile_offsets[g],
            tok_cand_offsets[g],
            cand_2w_offsets[g],
            stop_starts[g],
            stop_lens[g],
        ]
        for g in range(num_groups)
    ]

    return _VocabPlan(
        num_groups=num_groups,
        vocab_size=vocab_size,
        n_tiles=n_tiles,
        eff_kv_len=(
            kv_len if (req_to_token is not None and kv_len > 0 and not final) else 0
        ),
        has_any_stop=s_cur > 0,
        num_tile_blocks=max(
            (max_tile_len + RADIX_FLAT_TILE_SIZE - 1) // RADIX_FLAT_TILE_SIZE, 1
        ),
        num_sel_blocks=max((max_target_tiles + 31) // 32, 1),
        max_tile_len=max_tile_len,
        max_target_tiles=max_target_tiles,
        max_tok_len=max_tok_len,
        max_kcand_g=max_kcand_g,
        total_rows=row_offsets[-1],
        total_beams=offsets[-1],
        total_2w=max(cand_2w_offsets[-1], 1),
        total_tile_keys=max(tile_key_offsets[-1], 1),
        total_sel_tiles=max(sel_tile_offsets[-1], 1),
        total_tok_cands=max(tok_cand_offsets[-1], 1),
        offsets=offsets,
        cand_2w_offsets=cand_2w_offsets,
        row_offsets=row_offsets,
        desc=pool.upload_desc(desc_rows),
        tile_rdesc=pool.tile_radix.upload_radix_desc(tile_rdesc_rows),
        tok_rdesc=pool.tok_radix.upload_radix_desc(tok_rdesc_rows),
        stop_ids_flat=stop_ids_flat,
    )


def cutedsl_select_vocab_beams(
    *,
    leader_logits: torch.Tensor,
    leader_normalizer: Optional[torch.Tensor] = None,
    leader_rows: Sequence[int],
    tail_logits: Optional[torch.Tensor] = None,
    tail_normalizer: Optional[torch.Tensor] = None,
    tail_starts: Optional[Sequence[int]] = None,
    beam_widths: Sequence[int],
    cum_logprobs: torch.Tensor,
    first_step: bool = False,
    final: bool = False,
    stop_token_ids: Optional[Sequence[torch.Tensor]] = None,
    req_to_token: Optional[torch.Tensor] = None,
    kv_rows: Optional[torch.Tensor] = None,
    kv_starts: Optional[Sequence[int]] = None,
    kv_len: int = 0,
    workspace: Optional[VocabWorkspacePool] = None,
) -> CuteVocabSelection:
    """CuTe-DSL multi-group unconstrained vocabulary beam selection with data-tile pruning."""
    device = leader_logits.device
    vocab_size = leader_logits.shape[1]
    n_tiles = math.ceil(vocab_size / VOCAB_TILE_N)
    leader_logits, leader_normalizer, t_logits, t_norm = prepare_vocab_logits_and_stats(
        leader_logits, leader_normalizer, tail_logits, tail_normalizer, 2 + n_tiles
    )

    pool = workspace if workspace is not None else _get_vocab_pool(device)
    plan = _build_vocab_plan(
        pool=pool,
        device=device,
        vocab_size=vocab_size,
        n_tiles=n_tiles,
        leader_rows=leader_rows,
        tail_starts=tail_starts,
        beam_widths=beam_widths,
        first_step=first_step,
        final=final,
        stop_token_ids=stop_token_ids,
        req_to_token=req_to_token,
        kv_starts=kv_starts,
        kv_len=kv_len,
    )

    tile_keys = torch.empty(plan.total_tile_keys, dtype=torch.int32, device=device)
    tok_keys = torch.empty(plan.total_tok_cands, dtype=torch.int32, device=device)
    tok_flat = torch.empty(plan.total_tok_cands, dtype=torch.int32, device=device)
    out_tokens = torch.empty(plan.total_beams, dtype=torch.int64, device=device)
    out_parents = torch.empty(plan.total_beams, dtype=torch.int64, device=device)
    out_scores = torch.empty(plan.total_beams, dtype=torch.float32, device=device)

    old_kv, new_kv = None, None
    if plan.eff_kv_len > 0:
        assert kv_rows is not None
        old_kv = torch.empty(
            (plan.total_rows, plan.eff_kv_len), dtype=torch.int32, device=device
        )
        new_kv = torch.empty(
            (plan.total_beams, plan.eff_kv_len), dtype=torch.int32, device=device
        )
    old_kv_arg = old_kv if old_kv is not None else pool.dummy_i32_2d
    new_kv_arg = new_kv if new_kv is not None else pool.dummy_i32_2d
    req_tok_arg = req_to_token if plan.eff_kv_len > 0 else pool.dummy_i32_2d
    kv_rows_arg = (
        kv_rows.contiguous().view(-1)
        if plan.eff_kv_len > 0
        else pool.tile_radix.dummy_i64_1d
    )

    has_kv_remap = plan.eff_kv_len > 0
    t1, k1, k_route = _compile_vocab_bookends(
        leader_logits.dtype, first_step, has_kv_remap, plan.has_any_stop
    )
    cum_flat = cum_logprobs.contiguous().view(-1)

    t1(
        leader_normalizer,
        t_norm,
        plan.desc,
        cum_flat,
        tile_keys,
        old_kv_arg,
        req_tok_arg,
        kv_rows_arg,
        pool.tile_radix.hist1[: plan.num_groups],
        pool.tile_radix.meta[: plan.num_groups],
        int(n_tiles),
        int(plan.num_tile_blocks),
        int(plan.eff_kv_len),
    )
    sel_tiles_ranked = launch_radix_topk_from_hist1(
        keys_u32=tile_keys,
        radix_desc=plan.tile_rdesc,
        state=pool.tile_radix,
        num_groups=plan.num_groups,
        total_out_k=plan.total_sel_tiles,
        max_len_g=plan.max_tile_len,
        max_k_g=plan.max_target_tiles,
        sorted_output=True,
    )

    k1(
        leader_logits,
        t_logits,
        leader_normalizer,
        t_norm,
        plan.desc,
        cum_flat,
        sel_tiles_ranked,
        tok_keys,
        tok_flat,
        pool.tok_radix.hist1[: plan.num_groups],
        pool.tok_radix.meta[: plan.num_groups],
        int(vocab_size),
        int(n_tiles),
        int(plan.num_sel_blocks),
    )
    ranked_toks = launch_radix_topk_from_hist1(
        keys_u32=tok_keys,
        radix_desc=plan.tok_rdesc,
        state=pool.tok_radix,
        num_groups=plan.num_groups,
        total_out_k=plan.total_2w,
        max_len_g=plan.max_tok_len,
        max_k_g=plan.max_kcand_g,
        payload_i32=tok_flat,
        skip_zero_key=True,
        sorted_output=True,
    )

    num_survivors = fin_tokens = fin_parent_idx = fin_cum_logprobs = num_finished = None
    if not final and plan.has_any_stop:
        num_survivors = torch.empty(plan.num_groups, dtype=torch.int64, device=device)
        fin_tokens = torch.empty(plan.total_2w, dtype=torch.int64, device=device)
        fin_parent_idx = torch.empty(plan.total_2w, dtype=torch.int64, device=device)
        fin_cum_logprobs = torch.empty(
            plan.total_2w, dtype=torch.float32, device=device
        )
        num_finished = torch.empty(plan.num_groups, dtype=torch.int64, device=device)

    k_route(
        ranked_toks,
        plan.desc,
        leader_normalizer,
        cum_flat,
        plan.stop_ids_flat,
        out_tokens,
        out_parents,
        out_scores,
        num_survivors if num_survivors is not None else pool.tile_radix.dummy_i64_1d,
        fin_tokens if fin_tokens is not None else pool.tile_radix.dummy_i64_1d,
        fin_parent_idx if fin_parent_idx is not None else pool.tile_radix.dummy_i64_1d,
        fin_cum_logprobs if fin_cum_logprobs is not None else pool.dummy_f32_1d,
        num_finished if num_finished is not None else pool.tile_radix.dummy_i64_1d,
        old_kv_arg,
        new_kv_arg,
        req_tok_arg,
        kv_rows_arg,
        int(vocab_size),
        int(plan.eff_kv_len),
    )
    return CuteVocabSelection(
        tokens=out_tokens,
        parent_idx=out_parents,
        cum_logprobs=out_scores,
        num_survivors=num_survivors,
        fin_tokens=fin_tokens,
        fin_parent_idx=fin_parent_idx,
        fin_cum_logprobs=fin_cum_logprobs,
        num_finished=num_finished,
        old_kv=old_kv,
        new_kv=new_kv,
        offsets=plan.offsets,
        cand_2w_offsets=plan.cand_2w_offsets,
        row_offsets=plan.row_offsets,
    )
