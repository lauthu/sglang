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
"""Fused BF16 LM-head projection with online full-vocabulary LSE and SID extraction.

Stage 1 of Two-Stage MegaBeamSelection for trie-constrained beam search
(`gemm.fused_trie_head_project` on SM90, SM100, and SM120). Computes in a single
LM-head pass without materializing `[rows, vocab]` logits:
- FP32 MMA accumulation rounded to BF16 (matching `_project_lm_head`), optional
  `logit_scale` (matching BF16 `Tensor.mul_`) and `final_logit_softcapping` in FP32;
- active-depth SID codebook logits `[rows, codebook_size]` in FP32;
- per-row full-vocabulary normalizer `[rows, 2]` as `(row_max, row_log_sum)` in FP32,
  merged from per-N-tile online LSE partials via a CuTe-DSL reduction kernel.
"""

from __future__ import annotations

import functools
import math
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import quack.layout_utils as layout_utils
import torch
from cutlass import Boolean, Float32, Int32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from quack.activation import tanh as quack_tanh
from quack.compile_utils import make_fake_tensor
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import F2
from quack.epilogue.ops import (
    ColVecLoad,
    EpiOp,
    OnlineLSEReduce,
    Scalar,
    assume_stride_divisibility,
)

# quack-kernels 0.6.4 launches SM120 GEMMs with PDL without waiting on the prior
# grid (0.6.5 adds the wait); disable PDL until quack >= 0.6.5 is pinned.
_SM120_POST_INIT_ATTRS = (("use_pdl", False),)
LM_HEAD_TILE_M = 128
LM_HEAD_TILE_N = 128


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
def _round_bf16_scalar(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            "{ .reg .b16 tmp; cvt.rn.bf16.f32 tmp, $1; cvt.f32.bf16 $0, tmp; }",
            "=f,f",
            [Float32(x).ir_value(loc=loc, ip=ip)],
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def round_bf16_f32(x, *, loc=None, ip=None):
    if const_expr(isinstance(x, tuple)):
        return F2(
            _round_bf16_scalar(x[0], loc=loc, ip=ip),
            _round_bf16_scalar(x[1], loc=loc, ip=ip),
        )
    return _round_bf16_scalar(x, loc=loc, ip=ip)


@dsl_user_op
def softcap_f32(z, inv_softcap: Float32, softcap: Float32, *, loc=None, ip=None):
    # F2 supports packed *, not /, and quack.activation.tanh returns a plain tuple on SM100.
    t = quack_tanh(z * inv_softcap, loc=loc, ip=ip)
    if const_expr(isinstance(t, tuple)):
        return F2(t[0], t[1]) * softcap
    return t * softcap


def build_lm_head_epilogue_mod(
    *,
    outs: dict,
    out_keys: Tuple[str, ...],
    has_scale: bool,
    has_softcap: bool,
    extra_ops: Tuple[object, ...] = (),
):
    """Builds a `@gemm_epilogue` module applying BF16 rounding + optional scale/softcap."""
    ops = {}
    if has_scale:
        ops["logit_scale"] = Scalar("logit_scale", Float32)
    if has_softcap:
        ops["inv_softcap"] = Scalar("inv_softcap", Float32)
        ops["softcap"] = Scalar("softcap", Float32)

    def _pack(z):
        return {k: z for k in out_keys}

    if not has_scale and not has_softcap:

        @gemm_epilogue(outs=outs, extra_ops=extra_ops)
        def _epi_plain(acc):
            return _pack(round_bf16_f32(acc))

        return _epi_plain

    if has_scale and not has_softcap:

        @gemm_epilogue(ops=ops, outs=outs, extra_ops=extra_ops)
        def _epi_scale(acc, logit_scale):
            return _pack(round_bf16_f32(round_bf16_f32(acc) * logit_scale))

        return _epi_scale

    if not has_scale and has_softcap:

        @gemm_epilogue(ops=ops, outs=outs, extra_ops=extra_ops)
        def _epi_softcap(acc, inv_softcap, softcap):
            return _pack(softcap_f32(round_bf16_f32(acc), inv_softcap, softcap))

        return _epi_softcap

    @gemm_epilogue(ops=ops, outs=outs, extra_ops=extra_ops)
    def _epi_scale_softcap(acc, logit_scale, inv_softcap, softcap):
        z = round_bf16_f32(round_bf16_f32(acc) * logit_scale)
        return _pack(softcap_f32(z, inv_softcap, softcap))

    return _epi_scale_softcap


class _MergeLseKernel:
    """Merges `[rows, n_tiles]` LSE partials (and optional `tile_max`) into `mNormOut`."""

    def __init__(self, n_tiles: int, pack_tile_max: bool):
        self.n_tiles = int(n_tiles)
        self.pack_tile_max = bool(pack_tile_max)

    @cute.kernel
    def kernel(
        self,
        mLsePart: cute.Tensor,
        mTileMax: cute.Tensor,
        mNormOut: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane = tid % 32

        smem = cutlass.memory.SmemAllocator()
        sMax = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
        sSum = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)

        N_TILES = const_expr(self.n_tiles)
        m_acc = Float32(-math.inf)
        s_acc = Float32(0.0)
        idx = tid
        while idx < Int32(N_TILES):
            v = mLsePart[row, idx]
            if const_expr(self.pack_tile_max):
                mNormOut[row, Int32(2) + idx] = mTileMax[row, idx]
            nm = cute.arch.fmax(m_acc, v)
            ms = Float32(cutlass.select_(nm == Float32(-math.inf), Float32(0.0), nm))
            s_acc = s_acc * cute.math.exp(m_acc - ms, fastmath=True) + cute.math.exp(
                v - ms, fastmath=True
            )
            m_acc = nm
            idx = idx + Int32(256)

        for sh in cutlass.range_constexpr(5):
            om = cute.arch.shuffle_sync_bfly(m_acc, offset=1 << sh)
            os = cute.arch.shuffle_sync_bfly(s_acc, offset=1 << sh)
            nm = cute.arch.fmax(m_acc, om)
            ms = Float32(cutlass.select_(nm == Float32(-math.inf), Float32(0.0), nm))
            s_acc = s_acc * cute.math.exp(
                m_acc - ms, fastmath=True
            ) + os * cute.math.exp(om - ms, fastmath=True)
            m_acc = nm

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
                mNormOut[row, 0] = wm
                mNormOut[row, 1] = Float32(
                    cutlass.select_(
                        wm == Float32(-math.inf),
                        Float32(0.0),
                        cute.math.log(ws, fastmath=True),
                    )
                )

    @cute.jit
    def __call__(
        self,
        mLsePart: cute.Tensor,
        mTileMax: cute.Tensor,
        mNormOut: cute.Tensor,
        stream: cuda.CUstream,
    ):
        M = mNormOut.shape[0]
        self.kernel(mLsePart, mTileMax, mNormOut).launch(
            grid=[M, 1, 1],
            block=[256, 1, 1],
            smem=128,
            stream=stream,
        )


@functools.cache
def compiled_merge_lse(n_tiles: int, pack_tile_max: bool):
    m_sym = cute.sym_int()
    f_part = make_fake_tensor(Float32, (m_sym, n_tiles), leading_dim=1, divisibility=1)
    f_tmax = make_fake_tensor(
        Float32,
        (m_sym, n_tiles) if pack_tile_max else (1, 1),
        leading_dim=1,
        divisibility=1,
    )
    out_cols = (2 + n_tiles) if pack_tile_max else 2
    f_norm = make_fake_tensor(Float32, (m_sym, out_cols), leading_dim=1, divisibility=1)
    return cute.compile(
        _MergeLseKernel(n_tiles, pack_tile_max),
        f_part,
        f_tmax,
        f_norm,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


_SM90_SEMAPHORES: dict[int, torch.Tensor] = {}
_DUMMY_F32_2D: dict[int, torch.Tensor] = {}


def _sm90_semaphore(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    sem = _SM90_SEMAPHORES.get(idx)
    if sem is None:
        sem = torch.zeros((1,), dtype=torch.int32, device=device)
        _SM90_SEMAPHORES[idx] = sem
    return sem


def dummy_f32_2d(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    buf = _DUMMY_F32_2D.get(idx)
    if buf is None:
        buf = torch.zeros((1, 1), dtype=torch.float32, device=device)
        _DUMMY_F32_2D[idx] = buf
    return buf


def lm_head_gemm_supported_base(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    vocab_size: int,
) -> bool:
    if (
        not hidden_states.is_cuda
        or torch.version.hip is not None
        or hidden_states.ndim != 2
        or weight.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or not weight.is_contiguous()
        or hidden_states.shape[0] == 0
        or hidden_states.shape[1] != weight.shape[1]
        or hidden_states.shape[1] % 8 != 0
        or vocab_size <= 0
        or vocab_size > weight.shape[0]
        or hidden_states.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return False
    major, _ = torch.cuda.get_device_capability(hidden_states.device)
    return major in (9, 10, 12)


def launch_lm_head_gemm(
    mod,
    hidden_states: torch.Tensor,
    w_vocab: torch.Tensor,
    out_d: Optional[torch.Tensor],
    epi_args: dict,
    *,
    logit_scale: Optional[float],
    softcap: Optional[float],
) -> None:
    if logit_scale is not None and logit_scale != 1.0:
        epi_args["logit_scale"] = float(logit_scale)
    if softcap is not None and softcap > 0.0:
        epi_args["inv_softcap"] = 1.0 / float(softcap)
        epi_args["softcap"] = float(softcap)

    major, _ = torch.cuda.get_device_capability(hidden_states.device)
    sem = _sm90_semaphore(hidden_states.device) if major == 9 else None
    post_attrs = _SM120_POST_INIT_ATTRS if major == 12 else ()
    # SM10x 2-CTA tcgen05 splits tile_M=256 across cluster_M=2 (128 CTA-local rows).
    tile_m = 256 if major == 10 else LM_HEAD_TILE_M
    cluster_m = 2 if major == 10 else 1
    pingpong = major != 10

    mod.gemm(
        hidden_states,
        w_vocab,
        out_d,
        None,
        epi_args=epi_args,
        tile_M=tile_m,
        tile_N=LM_HEAD_TILE_N,
        cluster_M=cluster_m,
        cluster_N=1,
        pingpong=pingpong,
        persistent=True,
        is_dynamic_persistent=True,
        tile_count_semaphore=sem,
        post_init_attrs=post_attrs,
    )


class ActiveSidExtract(EpiOp):
    """Extracts per-row active SID logits `[rows, codebook_size]` in GEMM epilogue."""

    fn_port = "sink"

    def __init__(
        self,
        name: str,
        depths_op: ColVecLoad,
        token_start: int,
        codebook_size: int,
        min_sid_col: int,
        max_sid_col: int,
    ):
        super().__init__(name)
        self.depths_op = depths_op
        self.token_start = int(token_start)
        self.codebook_size = int(codebook_size)
        self.min_sid_col = int(min_sid_col)
        self.max_sid_col = int(max_sid_col)

    def config_key(self):
        return (
            self.depths_op.cache_key(),
            self.token_start,
            self.codebook_size,
            self.min_sid_col,
            self.max_sid_col,
        )

    def host_arg_key(self, value):
        return None if value is None else (cutlass.Float32, value.ndim)

    def host_fake_arg(self, key, fctx):
        return make_fake_tensor(
            cutlass.Float32,
            (fctx.m, self.codebook_size),
            leading_dim=1,
            divisibility=1,
        )

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    def sink_alloc_shape(self, lead, n, tile_m, tile_n, num_seqs=None):
        return (*lead, self.codebook_size)

    def host_validate(self, value, *, m, n, tile_M, tile_N, batch, varlen_m, epi_args):
        pass

    def get_smem_tensor(self, gemm, params, storage_epi):
        return getattr(storage_epi, f"s_{self.depths_op.name}").get_tensor(
            cute.make_layout(gemm.cta_tile_shape_mnk[0])
        )

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        vec_mma_layout = cute.make_layout((ctx.tile_M, ctx.tile_N), stride=(1, 0))
        tDrRef = ctx.partition_for_epilogue_fn(
            cute.make_rmem_tensor(vec_mma_layout, Float32)
        )
        tDcD = ctx.partition_for_epilogue_fn(
            cute.make_identity_tensor((ctx.tile_M, ctx.tile_N))
        )
        if const_expr(ctx.varlen_manager.varlen_m):
            mOut = cute.domain_offset(
                (ctx.varlen_manager.params.cu_seqlens_m[ctx.batch_idx], 0), param
            )
        else:
            mOut = param
        gOut = cute.local_tile(
            mOut, (ctx.tile_M, self.codebook_size), (ctx.tile_coord_mnkl[0], 0)
        )
        limit_m = min(
            ctx.varlen_manager.len_m(ctx.batch_idx)
            - ctx.tile_coord_mnkl[0] * ctx.tile_M,
            ctx.tile_M,
        )
        limit_n = ctx.varlen_manager.len_n()
        n_off = ctx.tile_coord_mnkl[1] * ctx.tile_N
        tile_overlaps = (n_off + ctx.tile_N > self.min_sid_col) & (
            n_off < self.max_sid_col
        )
        return (
            smem_tensor,
            tDrRef,
            tDcD,
            gOut,
            limit_m,
            limit_n,
            n_off,
            Boolean(tile_overlaps),
        )

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        return (
            state[0],
            state[1][None, None, None, epi_coord[0], epi_coord[1]],
            state[2][None, None, None, epi_coord[0], epi_coord[1]],
            *state[3:],
        )

    @cute.jit
    def fn_sink_flush(self, gemm, state, frag):
        sDepths, ref_frag, coords, gOut, limit_m, limit_n, n_off, tile_overlaps = state
        if tile_overlaps:
            ref = ref_frag.layout
            frag_g = layout_utils.convert_layout_zero_stride(frag, ref)
            coords_g = layout_utils.convert_layout_zero_stride(coords, ref)
            lay_n = cute.composition(
                cute.make_layout(gemm.cta_tile_shape_mnk[:2], stride=(0, 1)),
                coords_g.layout,
            )
            n_aliased = const_expr(cute.size(frag_g, mode=[1]))
            n_slots = const_expr(cute.size(frag_g, mode=[0]))
            for si in cutlass.range_constexpr(n_slots):
                row = coords_g[si, 0][0]
                if row < limit_m:
                    row_start = Int32(self.token_start) + Int32(sDepths[row]) * Int32(
                        self.codebook_size
                    )
                    n_base = coords_g[si, 0][1] + n_off
                    for j in cutlass.range_constexpr(n_aliased):
                        col = n_base + cute.crd2idx((si, j), lay_n)
                        code = col - row_start
                        if (col < limit_n) & (code >= 0) & (code < self.codebook_size):
                            gOut[row, code] = frag_g[si, j]


@functools.cache
def _build_trie_stage1_mod(
    codebook_size: int,
    token_start: int,
    num_codebooks: int,
    has_scale: bool,
    has_softcap: bool,
):
    depths_op = ColVecLoad("depths")
    sid_extract_op = ActiveSidExtract(
        "sid_out",
        depths_op,
        token_start,
        codebook_size,
        token_start,
        token_start + num_codebooks * codebook_size,
    )
    return build_lm_head_epilogue_mod(
        outs={"lse": OnlineLSEReduce("lse"), "sid_out": sid_extract_op},
        out_keys=("lse", "sid_out"),
        has_scale=has_scale,
        has_softcap=has_softcap,
        extra_ops=(depths_op,),
    )


def fused_trie_head_projection_supported(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    depths: torch.Tensor,
    vocab_size: int,
) -> bool:
    """Whether CuTe-DSL fused trie projection covers this call on SM90/SM100/SM120."""
    return (
        depths.ndim == 1
        and depths.dtype == torch.int64
        and depths.is_contiguous()
        and depths.shape[0] == hidden_states.shape[0]
        and lm_head_gemm_supported_base(hidden_states, weight, vocab_size)
    )


def fused_trie_head_project(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    depths: torch.Tensor,
    *,
    vocab_size: int,
    token_start: int,
    codebook_size: int,
    num_codebooks: int = 3,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass BF16 LM-head projection returning `(sid_logits [M, C], normalizer [M, 2])`."""
    num_rows = hidden_states.shape[0]
    has_scale = logit_scale is not None and logit_scale != 1.0
    has_softcap = softcap is not None and softcap > 0.0

    n_tiles = math.ceil(vocab_size / LM_HEAD_TILE_N)
    lse_partials = torch.empty(
        (num_rows, n_tiles), dtype=torch.float32, device=hidden_states.device
    )
    sid_logits = torch.empty(
        (num_rows, codebook_size), dtype=torch.float32, device=hidden_states.device
    )
    mod = _build_trie_stage1_mod(
        codebook_size, token_start, num_codebooks, has_scale, has_softcap
    )
    launch_lm_head_gemm(
        mod,
        hidden_states,
        weight[:vocab_size],
        None,
        {"lse": lse_partials, "sid_out": sid_logits, "depths": depths},
        logit_scale=logit_scale,
        softcap=softcap,
    )

    normalizer = torch.empty(
        (num_rows, 2), dtype=torch.float32, device=hidden_states.device
    )
    compiled_merge_lse(n_tiles, False)(
        lse_partials, dummy_f32_2d(hidden_states.device), normalizer
    )
    return sid_logits, normalizer
