# SPDX-License-Identifier: Apache-2.0
"""Independent CuTe reduction used to calibrate the prefill FP32 tree.

Only startup probes and tests call this reference. Serving uses the
cooperative prefill kernel or the original per-request selector.
"""

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float16, Float32, Int16, Int32
from quack.compile_utils import make_fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map

_TORCH_TO_CUTE_DTYPE = {
    **torch2cute_dtype_map,
    torch.float16: Float16,
    torch.int16: Int16,
}

VOCAB_TILE_N = 128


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
