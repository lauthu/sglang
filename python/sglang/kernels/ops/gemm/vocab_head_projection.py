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
"""Fused BF16 LM-head projection with online LSE and per-128-column tile-max summaries.

Stage 1 of Two-Stage MegaBeamSelection for unconstrained vocabulary beam search
(`gemm.fused_vocab_head_project` on SM90, SM100, and SM120). Emits:
- `logits [rows, vocab_size]` (BF16, or FP32 when `softcap > 0`), reusing `out_logits`
  in place when aligned;
- `norm_and_tmax [rows, 2 + ceil(vocab_size / 128)]` in FP32 containing
  `(row_max, row_log_sum, tile_max[0 .. n_tiles - 1])` so Stage 2 skips `>99.8%`
  of global `[rows, vocab_size]` reads via exact upper-bound tile pruning.
"""

from __future__ import annotations

import functools
import math
from typing import Optional, Tuple

import torch
from quack.epilogue.ops import ColVecReduce, OnlineLSEReduce

from sglang.kernels.ops.gemm.trie_head_projection import (
    LM_HEAD_TILE_N,
    build_lm_head_epilogue_mod,
    compiled_merge_lse,
    launch_lm_head_gemm,
    lm_head_gemm_supported_base,
)


@functools.cache
def _build_vocab_stage1_mod(has_scale: bool, has_softcap: bool):
    return build_lm_head_epilogue_mod(
        outs={
            "lse": OnlineLSEReduce("lse"),
            "tile_max": ColVecReduce("tile_max", combine="max"),
        },
        out_keys=("D", "lse", "tile_max"),
        has_scale=has_scale,
        has_softcap=has_softcap,
    )


def fused_vocab_head_projection_supported(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    vocab_size: int,
) -> bool:
    """Whether CuTe-DSL non-trie fused LM-head + LSE + tile-max covers this call."""
    return vocab_size % 8 == 0 and lm_head_gemm_supported_base(
        hidden_states, weight, vocab_size
    )


def fused_vocab_head_project(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    vocab_size: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
    out_logits: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass non-trie BF16 LM-head projection returning `(logits [M, V], norm_and_tmax [M, 2 + n_tiles])`."""
    num_rows = hidden_states.shape[0]
    has_scale = logit_scale is not None and logit_scale != 1.0
    has_softcap = softcap is not None and softcap > 0.0

    out_dtype = torch.float32 if has_softcap else torch.bfloat16
    if (
        out_logits is not None
        and out_logits.dtype == out_dtype
        and out_logits.shape == (num_rows, vocab_size)
        and out_logits.is_contiguous()
        and out_logits.data_ptr() % 16 == 0
    ):
        logits = out_logits
    else:
        logits = torch.empty(
            (num_rows, vocab_size), dtype=out_dtype, device=hidden_states.device
        )

    n_tiles = math.ceil(vocab_size / LM_HEAD_TILE_N)
    lse_partials = torch.empty(
        (num_rows, n_tiles), dtype=torch.float32, device=hidden_states.device
    )
    tile_max = torch.empty(
        (num_rows, n_tiles), dtype=torch.float32, device=hidden_states.device
    )
    mod = _build_vocab_stage1_mod(has_scale, has_softcap)
    launch_lm_head_gemm(
        mod,
        hidden_states,
        weight[:vocab_size],
        logits,
        {"lse": lse_partials, "tile_max": tile_max},
        logit_scale=logit_scale,
        softcap=softcap,
    )

    norm_and_tmax = torch.empty(
        (num_rows, 2 + n_tiles), dtype=torch.float32, device=hidden_states.device
    )
    compiled_merge_lse(n_tiles, True)(lse_partials, tile_max, norm_and_tmax)
    return logits, norm_and_tmax
