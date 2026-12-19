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

from sglang.kernels.ops.gemm.trie_head_projection import (
    LM_HEAD_TILE_N,
    build_lm_head_epilogue_mod,
    launch_lm_head_gemm,
    lm_head_gemm_supported_base,
    merge_tile_stats,
)


@functools.cache
def _build_vocab_stage1_mod(has_scale: bool, has_softcap: bool, check_oob: bool):
    return build_lm_head_epilogue_mod(
        outs={},
        out_keys=("D",),
        has_scale=has_scale,
        has_softcap=has_softcap,
        check_oob=check_oob,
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
    defer_merge: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return logits [M, V] and normalizer with tile maxima [M, 2 + n_tiles].

    With defer_merge, return packed int64 (max, shifted exp sum) per tile
    instead of the normalizer so selection can perform the row reduction.
    """
    num_rows = hidden_states.shape[0]
    has_scale = logit_scale is not None and logit_scale != 1.0
    has_softcap = softcap is not None and softcap > 0.0

    out_dtype = torch.float32 if has_softcap else torch.bfloat16
    if (
        out_logits is not None
        and out_logits.device == hidden_states.device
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
    tile_stats = torch.empty(
        (num_rows, n_tiles), dtype=torch.int64, device=hidden_states.device
    )
    mod = _build_vocab_stage1_mod(
        has_scale, has_softcap, check_oob=vocab_size % LM_HEAD_TILE_N != 0
    )
    launch_lm_head_gemm(
        mod,
        hidden_states,
        weight[:vocab_size],
        logits,
        {"tile_stats": tile_stats},
        logit_scale=logit_scale,
        softcap=softcap,
    )

    if defer_merge:
        return logits, tile_stats
    return logits, merge_tile_stats(tile_stats, pack_tile_max=True)
