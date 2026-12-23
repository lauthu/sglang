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
"""Fused BF16 LM-head projection for trie beam search on SM90, SM100 and SM120.

One GEMM extracts the active SID codebook and computes online full-vocabulary
LSE statistics without writing the full logits. Its epilogue rounds the FP32
accumulator to BF16, applies optional BF16 scaling and uses the same values
for both outputs. Merging the tile statistics can round
differently from reducing the original 8192-column chunks.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import quack.layout_utils as layout_utils
import torch
from cutlass import Boolean, Float32, Int32, Int64, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from quack.compile_utils import make_fake_tensor
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import F2
from quack.epilogue.ops import (
    EpiOp,
    OnlineLSEReduce,
    Scalar,
    assume_stride_divisibility,
)
from quack.utils import f32x2_to_i64

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.beam.cute_utils import _asm
from sglang.kernels.ops.gemm.beam.tiles import LM_HEAD_TILE_M, LM_HEAD_TILE_N, num_tiles

# Preserve the validated SM120 launch order. QuACK 0.6.5 adds the grid
# wait, but enabling PDL here also changes scheduling of the consumer.
_SM120_POST_INIT_ATTRS = (("use_pdl", False),)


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


class _TileLsePair(OnlineLSEReduce):
    """Store Quack's online (max, shifted exp sum) as two FP32s in one word.

    An absolute FP32 tile LSE would round away part of the log-sum when
    logits have a large common offset. Merge the shifted sums before taking
    the only logarithm, keeping the same row-max contract as log-softmax.
    """

    host_finalize = None

    @cute.jit
    def _finalize(self, vals):
        # A bitcast preserves both FP32 values and avoids a separate max reduction.
        return f32x2_to_i64(vals[0], vals[1])


class _MergeLseKernel:
    """Merge (tile_max, shifted exp sum) pairs into (row_max, row_log_sum)."""

    def __init__(self, n_tiles: int):
        self.n_tiles = int(n_tiles)

    @cute.kernel
    def kernel(self, stats: cute.Tensor, norm: cute.Tensor):
        from sglang.kernels.ops.sampling.beam.online_lse import reduce_row

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(16), byte_alignment=16
        )
        mx, lse = reduce_row(stats[row, None], Int32(0), warp, Int32(self.n_tiles))
        if tid == 0:
            norm[row, 0] = mx
            norm[row, 1] = lse

    @cute.jit
    def __call__(self, stats: cute.Tensor, norm: cute.Tensor, stream: cuda.CUstream):
        self.kernel(stats, norm).launch(
            grid=[norm.shape[0], 1, 1],
            block=[256, 1, 1],
            smem=128,
            stream=stream,
        )


@functools.cache
def compiled_merge_lse(n_tiles: int, device: torch.device):
    with torch.cuda.device(device):
        m_sym = cute.sym_int()
        f_stats = make_fake_tensor(
            Int64, (m_sym, n_tiles), leading_dim=1, divisibility=1
        )
        f_norm = make_fake_tensor(Float32, (m_sym, 2), leading_dim=1, divisibility=1)
        return cute.compile(
            _MergeLseKernel(n_tiles),
            f_stats,
            f_norm,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def merge_tile_stats(tile_stats: torch.Tensor) -> torch.Tensor:
    """Merge packed tile partials into FP32 [rows, 2] row maxima and shifted log sums."""
    if (
        tile_stats.ndim != 2
        or not tile_stats.is_cuda
        or tile_stats.dtype != torch.int64
        or not tile_stats.is_contiguous()
        or tile_stats.shape[1] == 0
    ):
        raise ValueError("Expected contiguous CUDA int64 [rows, tiles] LM-head stats")
    rows, n_tiles = tile_stats.shape
    norm = torch.empty((rows, 2), dtype=torch.float32, device=tile_stats.device)
    if rows:
        compiled_merge_lse(n_tiles, tile_stats.device)(tile_stats, norm)
    return norm


def launch_lm_head_gemm(
    mod,
    hidden_states: torch.Tensor,
    w_vocab: torch.Tensor,
    out_d: Optional[torch.Tensor],
    epi_args: dict,
    *,
    logit_scale: Optional[float] = None,
    static_sm90: bool = False,
) -> None:
    if logit_scale is not None and logit_scale != 1.0:
        epi_args["logit_scale"] = float(logit_scale)

    cuda_arch = current_arch().cuda
    assert cuda_arch is not None
    major = cuda_arch.major
    # Deferred trie selection on SM90 uses a static schedule to avoid
    # capturing a separate counter initialization kernel before the GEMM.
    static_schedule = major == 9 and static_sm90
    # The SM90 dynamic scheduler mutates this work counter. A launch-local
    # allocation keeps overlapping streams and separately captured graphs
    # independent, with the zero initialization captured alongside the GEMM.
    sem = (
        torch.zeros(1, dtype=torch.int32, device=hidden_states.device)
        if major == 9 and not static_schedule
        else None
    )
    post_attrs = _SM120_POST_INIT_ATTRS if major == 12 else ()
    # SM10x 2-CTA tcgen05 splits tile_M=256 across cluster_M=2 (128 CTA-local rows).
    tile_m = 256 if major == 10 else LM_HEAD_TILE_M
    cluster_m = 2 if major == 10 or static_schedule else 1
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
        is_dynamic_persistent=not static_schedule,
        tile_count_semaphore=sem,
        post_init_attrs=post_attrs,
    )


class _RowDepths(EpiOp):
    """Pass the depth vector to the SID sink without staging it for every N tile."""

    def host_fake_arg(self, key, fctx):
        dtype, _ = key
        return make_fake_tensor(dtype, (fctx.m,), leading_dim=0, divisibility=1)

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    def epi_m_major_score(self, arg_tensor, gemm):
        # Preserve the N-major subtile order previously selected by ColVecLoad.
        return -1


class ActiveSidExtract(EpiOp):
    """Extracts per-row active SID logits `[rows, codebook_size]` in GEMM epilogue."""

    fn_port = "sink"

    def __init__(
        self,
        name: str,
        depths_op: _RowDepths,
        token_start: int,
        codebook_size: int,
        num_codebooks: int,
        *,
        physical_rows: Optional[int] = None,
    ):
        super().__init__(name)
        self.depths_op = depths_op
        self.token_start = int(token_start)
        self.codebook_size = int(codebook_size)
        self.max_sid_col = self.token_start + int(num_codebooks) * self.codebook_size
        # Batched D1 projection fixes the active band at launch. Its companion
        # vector maps packed GEMM rows back to the full batch output instead.
        self.physical_rows = physical_rows

    def config_key(self):
        return (
            self.depths_op.cache_key(),
            self.token_start,
            self.codebook_size,
            self.max_sid_col,
            self.physical_rows is not None,
        )

    def host_fake_arg(self, key, fctx):
        return make_fake_tensor(
            cutlass.Float32,
            (
                cute.sym_int() if self.physical_rows is not None else fctx.m,
                self.codebook_size,
            ),
            leading_dim=1,
            divisibility=1,
        )

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    def sink_alloc_shape(self, lead, n, tile_m, tile_n, num_seqs=None):
        # QuACK validates supplied sinks against this shape. A batched D1 launch
        # reads a subset of GEMM rows but scatters into the full batch.
        if self.physical_rows is not None:
            return (self.physical_rows, self.codebook_size)
        return (*lead, self.codebook_size)

    def get_smem_tensor(self, gemm, params, storage_epi):
        # QuACK passes the companion tensor to begin() through this hook.
        # Return the global view directly. No shared storage or copy is needed.
        return getattr(params, self.depths_op.name)

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        vec_mma_layout = cute.make_layout((ctx.tile_M, ctx.tile_N), stride=(1, 0))
        tDrRef = ctx.partition_for_epilogue_fn(
            cute.make_rmem_tensor(vec_mma_layout, Float32)
        )
        tDcD = ctx.partition_for_epilogue_fn(
            cute.make_identity_tensor((ctx.tile_M, ctx.tile_N))
        )
        tile_m = ctx.tile_coord_mnkl[0]
        gDepths = cute.local_tile(smem_tensor, (ctx.tile_M,), (tile_m,))
        if const_expr(self.physical_rows is not None):
            gOut = param
        else:
            gOut = cute.local_tile(param, (ctx.tile_M, self.codebook_size), (tile_m, 0))
        limit_m = min(
            ctx.varlen_manager.len_m(ctx.batch_idx) - tile_m * ctx.tile_M,
            ctx.tile_M,
        )
        limit_n = ctx.varlen_manager.len_n()
        n_off = ctx.tile_coord_mnkl[1] * ctx.tile_N
        tile_overlaps = (n_off + ctx.tile_N > self.token_start) & (
            n_off < self.max_sid_col
        )
        return (
            gDepths,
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
        gDepths, ref_frag, coords, gOut, limit_m, limit_n, n_off, tile_overlaps = state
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
                    if const_expr(self.physical_rows is not None):
                        dst = Int32(gDepths[row])
                        row_start = Int32(self.token_start)
                    else:
                        dst = row
                        row_start = Int32(self.token_start) + Int32(
                            gDepths[row]
                        ) * Int32(self.codebook_size)
                    n_base = coords_g[si, 0][1] + n_off
                    for j in cutlass.range_constexpr(n_aliased):
                        col = n_base + cute.crd2idx((si, j), lay_n)
                        code = col - row_start
                        if (col < limit_n) & (code >= 0) & (code < self.codebook_size):
                            gOut[dst, code] = frag_g[si, j]


def _projection_mod(
    codebook_size: int,
    token_start: int,
    num_codebooks: int,
    has_scale: bool = False,
    *,
    check_oob: bool,
    physical_rows: Optional[int] = None,
    stats=None,
    extra_ops=(),
):
    """Attach the active SID sink to full or compacted statistics when requested."""
    if stats is None:
        stats = _TileLsePair("tile_stats", check_oob=check_oob)
    outs = {"tile_stats": stats}
    if codebook_size:
        # Full projection reads per-row depths. Batched D1 fixes the band at launch
        # and uses the companion vector to scatter logits back to physical rows.
        rows = _RowDepths("depths" if physical_rows is None else "rows")
        outs["sid_out"] = ActiveSidExtract(
            "sid_out",
            rows,
            token_start,
            codebook_size,
            num_codebooks,
            physical_rows=physical_rows,
        )
        extra_ops = (rows, *extra_ops)
    ops = {}
    if has_scale:
        ops["logit_scale"] = Scalar("logit_scale", Float32)

    # QuACK derives scalar operands from the selected epilogue signature.
    epilogue = gemm_epilogue(ops=ops, outs=outs, extra_ops=extra_ops)
    out_keys = tuple(outs)

    def _pack(z):
        return {k: z for k in out_keys}

    if not has_scale:

        @epilogue
        def _epi_plain(acc):
            return _pack(round_bf16_f32(acc))

        return _epi_plain

    @epilogue
    def _epi_scale(acc, logit_scale):
        return _pack(round_bf16_f32(round_bf16_f32(acc) * logit_scale))

    return _epi_scale


# Cache before constructing QuACK operations, which belong to one module.
_build_trie_stage1_mod = functools.cache(_projection_mod)


def fused_trie_head_projection_supported(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    depths: torch.Tensor,
    vocab_size: int,
) -> bool:
    """Whether CuTe-DSL fused trie projection covers this call on SM90/SM100/SM120."""
    if (
        not hidden_states.is_cuda
        or hidden_states.ndim != 2
        or weight.ndim != 2
        or depths.ndim != 1
        or depths.device != hidden_states.device
        or depths.dtype != torch.int64
        or not depths.is_contiguous()
        or depths.shape[0] != hidden_states.shape[0]
        or weight.device != hidden_states.device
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
    cuda_arch = current_arch().cuda
    return cuda_arch is not None and cuda_arch.major in (9, 10, 12)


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
    defer_merge: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return SID logits [M, C] and the full-vocabulary normalizer [M, 2].

    Inputs must satisfy fused_trie_head_projection_supported. All codebooks
    must fit in the logical vocabulary, excluding any padded weight rows.
    The caller supplies one depth in [0, num_codebooks) per row. We do not
    read depths on the host, so this call can run during graph capture.

    With defer_merge, the cooperative selector consumes [M, ceil(V / 128)]
    int64 words, each packing an FP32 tile maximum and shifted exponential sum.
    """
    if (
        token_start < 0
        or codebook_size <= 0
        or num_codebooks <= 0
        or token_start + num_codebooks * codebook_size > vocab_size
        or vocab_size > weight.shape[0]
    ):
        raise ValueError("SID codebooks must fit in the logical LM-head vocabulary")
    num_rows = hidden_states.shape[0]
    has_scale = logit_scale is not None and logit_scale != 1.0

    n_tiles = num_tiles(vocab_size)
    tile_stats = torch.empty(
        (num_rows, n_tiles), dtype=torch.int64, device=hidden_states.device
    )
    sid_logits = torch.empty(
        (num_rows, codebook_size), dtype=torch.float32, device=hidden_states.device
    )
    mod = _build_trie_stage1_mod(
        codebook_size,
        token_start,
        num_codebooks,
        has_scale,
        check_oob=vocab_size % LM_HEAD_TILE_N != 0,
    )
    launch_lm_head_gemm(
        mod,
        hidden_states,
        weight[:vocab_size],
        None,
        {"sid_out": sid_logits, "depths": depths, "tile_stats": tile_stats},
        static_sm90=defer_merge,
        logit_scale=logit_scale,
    )

    if defer_merge:
        return sid_logits, tile_stats
    return sid_logits, merge_tile_stats(tile_stats)
