# SPDX-License-Identifier: Apache-2.0
"""Tile-aligned LM-head projections for dense D1 pruning on SM90, SM100 and SM120.

Each vocabulary tile has one owner, including any boundary tiles with both
SID and non-SID tokens. Only the D1 band emits logits. All
three bands use the original BF16 rounding and packed online LSE epilogue.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import quack.layout_utils as layout_utils
from cutlass import Float32, Int32, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from quack.compile_utils import make_fake_tensor
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.ops import _get_lane_warp_layouts

from sglang.kernels.ops.gemm.beam.cute_utils import _asm
from sglang.kernels.ops.gemm.beam.tiles import LM_HEAD_TILE_M, LM_HEAD_TILE_N, num_tiles
from sglang.kernels.ops.gemm.beam.trie_head_projection import (
    _build_trie_stage1_mod,
    _projection_mod,
    _RowDepths,
    _TileLsePair,
    launch_lm_head_gemm,
    round_bf16_f32,
)


@dsl_user_op
def _xor_partial(value: Float32, delta: Int32, *, loc=None, ip=None) -> Float32:
    """Exchange with a runtime-selected lane in the same four-lane group."""
    return Float32(
        _asm(
            T.f32(),
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            [
                Float32(value).ir_value(loc=loc, ip=ip),
                Int32(delta).ir_value(loc=loc, ip=ip),
            ],
            loc=loc,
            ip=ip,
        )
    )


class _RowShifts(_RowDepths):
    def host_fake_arg(self, key, fctx):
        # One packed word per four rows, not one element per GEMM row.
        dtype, _ = key
        return make_fake_tensor(dtype, (cute.sym_int(),), leading_dim=0, divisibility=1)


class _CompactedLse(_TileLsePair):
    """Preserve QuACK's ordered FP32 merges when a parent changes rows.

    In swap_shuffle_reduce the lane owning a row determines which operand
    of each merge is local, including which multiply participates in the
    FMA. XOR the partials by old_owner ^ new_owner before the original
    tree so each merge sees the original pair in the original order.
    SM100 already has one lane and one warp per row along N.
    """

    def __init__(self, major: int, check_oob: bool):
        super().__init__("tile_stats", check_oob=check_oob)
        self.major = major

    def config_key(self):
        return (*super().config_key(), self.major)

    def get_smem_tensor(self, gemm, params, storage_epi):
        smem = super().get_smem_tensor(gemm, params, storage_epi)
        return smem if self.major == 10 else (smem, params.shifts)

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        # Check the compiled partition before relying on the row-to-lane map.
        ref = ctx.tiled_copy_t2r is None
        copy = ctx.tiled_copy_r2s if ref else ctx.tiled_copy_t2r
        lanes, warps = _get_lane_warp_layouts(copy, ref)
        if const_expr(self.major == 10):
            assert const_expr(cute.size(lanes, mode=[1]) == 1)
            assert const_expr(cute.size(warps, mode=[1]) == 1)
            state = _TileLsePair.begin(self, gemm, param, smem_tensor, ctx)
        else:
            assert const_expr(ctx.tile_M == LM_HEAD_TILE_M)
            assert const_expr(cute.size(lanes, mode=[1]) == 4)
            n_warps = const_expr(1 if self.major == 9 else 2)
            assert const_expr(cute.size(warps, mode=[1]) == n_warps)
            smem, shifts = smem_tensor
            # Keep QuACK's original N-tail mask and append the row correction.
            lse = _TileLsePair.begin(self, gemm, param, smem, ctx)
            coords = ctx.partition_for_epilogue_fn(
                cute.make_identity_tensor((ctx.tile_M, ctx.tile_N))
            )
            base = ctx.tile_coord_mnkl[0] * ctx.tile_M
            state = (*lse, shifts, coords, base)
        return state

    @cute.jit
    def _end_loop_values(self, state, epi_coord):
        peak = state[0][None, None, None, epi_coord[0], epi_coord[1]]
        total = state[1][None, None, None, epi_coord[0], epi_coord[1]]
        if const_expr(self.major != 10):
            shifts, base = state[-3], state[-1]
            coords = state[-2][None, None, None, epi_coord[0], epi_coord[1]]
            rows = layout_utils.convert_layout_zero_stride(coords, peak.layout)[None, 0]
            m = layout_utils.convert_layout_zero_stride(peak, peak.layout)[None, 0]
            s = layout_utils.convert_layout_zero_stride(total, peak.layout)[None, 0]
            slots = const_expr(2 if self.major == 9 else 4)
            assert const_expr(cute.size(rows, mode=[0]) == slots)
            lay_m = cute.composition(
                cute.make_layout((LM_HEAD_TILE_M, LM_HEAD_TILE_N), stride=(1, 0)),
                rows.layout,
            )
            assert const_expr(cute.crd2idx(1, lay_m) == 8)
            # rank_and_gather packs rows at offsets 0, 8, 32, 40 into one
            # int32 in that order. Drop row bits 3 and 5 to index the word.
            row = rows[0][0]
            idx = (base >> 2) + ((row & 64) >> 2) + ((row & 16) >> 1) + (row & 7)
            if const_expr(self.major == 9):
                # A static cluster may include a padded CTA. Guard its load.
                # WGMMA owns two rows, selected by bit 3 within either pair.
                word = shifts[min(idx, shifts.shape[0] - 1)] >> ((row & 32) >> 1)
            else:
                assert const_expr(cute.crd2idx(2, lay_m) == 32)
                assert const_expr(cute.crd2idx(3, lay_m) == 40)
                word = shifts[idx]
            for j in cutlass.range_constexpr(slots):
                delta = (word >> (8 * j)) & (slots - 1)
                m[j] = _xor_partial(m[j], delta)
                s[j] = _xor_partial(s[j], delta)
        return peak, total


@functools.cache
def _compacted_mod(major, check_oob, physical_rows=None, codes=0, sid_start=0):
    return _projection_mod(
        codes,
        sid_start,
        1,
        check_oob=check_oob,
        physical_rows=physical_rows,
        stats=_CompactedLse(major, check_oob),
        extra_ops=() if major == 10 else (_RowShifts("shifts"),),
    )


def _bind(mod, hidden, weight, **args):
    return functools.partial(
        launch_lm_head_gemm, mod, hidden, weight, None, args, static_sm90=True
    )


@gemm_epilogue(outs={"tile_stats": _TileLsePair("tile_stats", check_oob=False)})
def _dense_sid_epilogue(acc):
    # Keep the full head's rounding and tile reduction. QuACK stages the
    # dense output through shared memory instead of scattering each column.
    z = round_bf16_f32(acc)
    return {"D": z, "tile_stats": z}


def bind_dense_sid(hidden, weight, stats, output):
    return functools.partial(
        launch_lm_head_gemm,
        _dense_sid_epilogue,
        hidden,
        weight,
        output,
        {"tile_stats": stats},
    )


def bind_sid_projection(hidden, weight, stats, logits, depths, token_start):
    """Project the D1 band or the full fallback, with IDs local to this view."""
    tail = len(weight) % LM_HEAD_TILE_N != 0
    mod = _build_trie_stage1_mod(logits.shape[1], token_start, 3, False, check_oob=tail)
    return _bind(mod, hidden, weight, tile_stats=stats, sid_out=logits, depths=depths)


def bind_shifted_projection(
    hidden, weight, stats, logits, rows, sid_start, shifts, major
):
    """Project one depth. Stats follow GEMM rows, logits go to physical rows.

    sid_start already includes the depth offset, relative to this weight view.
    Hopper also needs lane corrections to preserve the physical row's LSE.
    """
    mod = _compacted_mod(
        major, len(weight) % LM_HEAD_TILE_N != 0, *logits.shape, sid_start
    )
    extra = {} if major == 10 else {"shifts": shifts}
    return _bind(
        mod, hidden, weight, tile_stats=stats, sid_out=logits, rows=rows, **extra
    )


def bind_remaining_projection(hidden, before, after, stats, shifts, major):
    """Keep the original row stride across both statistics views."""
    split = num_tiles(len(before))
    extra = {} if major == 10 else {"shifts": shifts}
    # A small codebook may share the first or last vocabulary tile.
    launches = []
    for weight, view in ((before, stats[:, :split]), (after, stats[:, split:])):
        if len(weight):
            mod = _compacted_mod(major, len(weight) % LM_HEAD_TILE_N != 0)
            launches.append(_bind(mod, hidden, weight, tile_stats=view, **extra))
    return launches
