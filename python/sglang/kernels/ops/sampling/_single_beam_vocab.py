# SPDX-License-Identifier: Apache-2.0
"""Cooperative SM120 vocabulary selection for independent decode groups."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.sampling._single_beam import (
    MAX_GROUPS,
    NUM_TILES,
    get_reduction_mode,
    group_tensors,
    load_single_beam_jit,
    projection_pair,
    valid,
)
from sglang.kernels.ops.sampling.mega_vocab_select import CuteVocabSelection

_BINS = 2048
_STATE_WORDS = 4 + 6 * _BINS


@cache_once
def _module():
    return load_single_beam_jit(
        "single_beam_vocab",
        cuda_files=["sampling/single_beam_vocab.cuh"],
        cuda_wrappers=[("select", "single_beam::select_vocab")],
    )


def try_select_single_vocab(
    *,
    leader_logits: torch.Tensor,
    leader_tile_stats: torch.Tensor,
    leader_rows: Sequence[int],
    tail_logits: torch.Tensor | None,
    tail_tile_stats: torch.Tensor | None,
    tail_starts: Sequence[int] | None,
    beam_widths: Sequence[int],
    cum_logprobs: torch.Tensor | Sequence[torch.Tensor],
    first_step: bool = False,
    final: bool = False,
    stop_token_ids: Sequence[torch.Tensor] | None = None,
    req_to_token: torch.Tensor | None = None,
    kv_rows: torch.Tensor | Sequence[torch.Tensor] | None = None,
    kv_starts: Sequence[int] | None = None,
    kv_len: int = 0,
) -> CuteVocabSelection | None:
    """Select from adjacent BF16 K1 views with 1187 full tiles and W <= 256.

    Only sorted, device-resident stop lists are used. Unsupported calls return
    None without modifying the KV table.
    """
    groups = len(beam_widths)
    if (
        first_step
        or not 1 <= groups <= MAX_GROUPS
        or len(leader_rows) != groups
        or tail_starts is None
        or len(tail_starts) != groups
        or tail_logits is None
        or leader_logits.ndim != 2
        or tail_logits.ndim != 2
        or groups > leader_logits.shape[0]
        or not leader_logits.is_cuda
        or leader_logits.device.index != torch.cuda.current_device()
    ):
        return None
    device = leader_logits.device
    leaders, tails = leader_logits.shape[0], tail_logits.shape[0]
    offsets = list(accumulate(beam_widths, initial=0))
    w = offsets[-1]
    if w > leaders + tails:
        return None
    for width, leader, tail in zip(beam_widths, leader_rows, tail_starts, strict=True):
        if (
            not 1 < width <= 256
            or not 0 <= leader < leaders
            or not 0 <= tail <= tails - (width - 1)
        ):
            return None
    logits = projection_pair(
        leader_logits,
        tail_logits,
        leaders + tails,
        NUM_TILES * 128,
        torch.bfloat16,
        device,
    )
    stats = projection_pair(
        leader_tile_stats,
        tail_tile_stats,
        leaders + tails,
        NUM_TILES,
        torch.int64,
        device,
    )
    if logits is None or stats is None or leader_tile_stats.shape[0] != leaders:
        return None
    # The scheduler keeps per-group tensors alive on the launch stream.
    # Pass them by reference to avoid packing them in separate GPU kernels.
    cum = group_tensors(cum_logprobs, beam_widths, device, torch.float32)
    if cum is None:
        return None
    # EOS routing uses one CTA per group. Limit its serial KV loop.
    if not final and not 0 <= kv_len <= 256:
        return None
    remap = not final and kv_len > 0
    rows = group_tensors(kv_rows, beam_widths, device, torch.int64) if remap else ()
    if remap and (
        rows is None
        or kv_starts is None
        or len(kv_starts) != groups
        or req_to_token is None
        or req_to_token.ndim != 2
        or req_to_token.shape[0] < w
        or not valid(req_to_token, device, torch.int32, req_to_token.shape)
        or any(not 0 <= start <= req_to_token.shape[1] - kv_len for start in kv_starts)
    ):
        return None

    stop_lengths = [0] * groups
    stops = []
    if not final and stop_token_ids is not None:
        if len(stop_token_ids) != groups:
            return None
        for i, ids in enumerate(stop_token_ids):
            if ids.numel():
                if not valid(ids, device, torch.int64, (ids.numel(),)):
                    return None
                stop_lengths[i] = ids.numel()
                stops.append(ids)
    layout = []
    for i, width in enumerate(beam_widths):
        layout.extend(
            (
                width,
                leader_rows[i],
                tail_starts[i],
                stop_lengths[i],
                kv_starts[i] if remap else 0,
            )
        )
    mode = get_reduction_mode(device, True)
    if mode is None:
        return None
    module = _module()
    if module is None:
        return None

    # Keys are reused between the tile and token rounds. The workspace also
    # holds winners, per-row norms and two independent int32 histogram sets.
    scratch = stats.new_empty((w * (NUM_TILES + 1) + groups * (_BINS + _STATE_WORDS),))
    n = 3 * w if stops else w
    out = stats.new_empty((2 * n + 2 * groups,))
    scores = cum[0].new_empty((n,))
    kv = req_to_token.new_empty((2, w, kv_len)) if remap else None
    if not module.select(
        logits,
        stats,
        cum,
        stops,
        req_to_token if remap else None,
        rows,
        kv,
        out,
        scores,
        scratch,
        layout,
        leaders,
        mode,
    ):
        return None
    return CuteVocabSelection(
        tokens=out[:w],
        parent_idx=out[n : n + w],
        cum_logprobs=scores[:w],
        num_survivors=out[-2 * groups : -groups] if stops else None,
        fin_tokens=out[w:n] if stops else None,
        fin_parent_idx=out[n + w : 2 * n] if stops else None,
        fin_cum_logprobs=scores[w:] if stops else None,
        num_finished=out[-groups:] if stops else None,
        old_kv=kv[0] if remap else None,
        new_kv=kv[1] if remap else None,
        offsets=offsets,
        cand_2w_offsets=[2 * o for o in offsets],
        row_offsets=offsets,
    )
