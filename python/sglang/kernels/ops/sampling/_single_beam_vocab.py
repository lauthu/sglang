# SPDX-License-Identifier: Apache-2.0
"""Cooperative SM120 vocabulary selection for a single decode group."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.sampling._single_beam import (
    NUM_TILES,
    get_reduction_mode,
    load_single_beam_jit,
    projection_pair,
    valid,
)
from sglang.kernels.ops.sampling.mega_vocab_select import CuteVocabSelection

_BINS = 2048
_STATE_WORDS = 2 + 6 * _BINS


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
    cum_logprobs: torch.Tensor,
    first_step: bool = False,
    final: bool = False,
    stop_token_ids: Sequence[torch.Tensor] | None = None,
    req_to_token: torch.Tensor | None = None,
    kv_rows: torch.Tensor | None = None,
    kv_starts: Sequence[int] | None = None,
    kv_len: int = 0,
) -> CuteVocabSelection | None:
    """Select from adjacent BF16 K1 views with 1187 full tiles and W <= 256.

    Only sorted, device-resident stop lists are used. Unsupported calls return
    None without modifying the KV table.
    """
    if (
        first_step
        or len(beam_widths) != 1
        or not 1 < beam_widths[0] <= 256
        or tuple(leader_rows) != (0,)
        or tail_starts is None
        or tuple(tail_starts) != (0,)
        or not leader_logits.is_cuda
        or leader_logits.device.index != torch.cuda.current_device()
    ):
        return None
    w, device = beam_widths[0], leader_logits.device
    logits = projection_pair(
        leader_logits, tail_logits, w, NUM_TILES * 128, torch.bfloat16, device
    )
    stats = projection_pair(
        leader_tile_stats, tail_tile_stats, w, NUM_TILES, torch.int64, device
    )
    if (
        logits is None
        or stats is None
        or not valid(cum_logprobs, device, torch.float32, (w,))
    ):
        return None
    stop = None
    if not final and stop_token_ids is not None:
        if len(stop_token_ids) != 1:
            return None
        ids = stop_token_ids[0]
        if ids.numel():
            if not valid(ids, device, torch.int64, (ids.numel(),)):
                return None
            stop = ids
    # EOS routing is a single CTA. Bound its serial per-survivor slot loop
    # to a single snapshot tile, leaving long decodes to the staged path.
    if not final and not 0 <= kv_len <= 256:
        return None
    remap = not final and kv_len > 0
    kv_start = 0
    if remap:
        if (
            kv_starts is None
            or len(kv_starts) != 1
            or req_to_token is None
            or req_to_token.ndim != 2
            or req_to_token.shape[0] < w
            or not valid(req_to_token, device, torch.int32, req_to_token.shape)
            or not valid(kv_rows, device, torch.int64, (w,))
            or not 0 <= kv_starts[0] <= req_to_token.shape[1] - kv_len
        ):
            return None
        kv_start = kv_starts[0]
    mode = get_reduction_mode(device, True)
    if mode is None:
        return None
    module = _module()
    if module is None:
        return None

    # Keys are reused between the tile and token rounds. The workspace also
    # holds winners, per-row norms and two independent int32 histogram sets.
    scratch = stats.new_empty((w * NUM_TILES + _BINS + w + _STATE_WORDS,))
    n = 3 * w if stop is not None else w
    out = stats.new_empty((2 * n + 2,))
    scores = cum_logprobs.new_empty((n,))
    kv = req_to_token.new_empty((2, w, kv_len)) if remap else None
    if not module.select(
        logits,
        stats,
        cum_logprobs,
        stop,
        req_to_token if remap else None,
        kv_rows if remap else None,
        kv,
        out,
        scores,
        scratch,
        kv_start,
        mode,
    ):
        return None
    return CuteVocabSelection(
        tokens=out[:w],
        parent_idx=out[n : n + w],
        cum_logprobs=scores[:w],
        num_survivors=out[-2:-1] if stop is not None else None,
        fin_tokens=out[w:n] if stop is not None else None,
        fin_parent_idx=out[n + w : 2 * n] if stop is not None else None,
        fin_cum_logprobs=scores[w:] if stop is not None else None,
        num_finished=out[-1:] if stop is not None else None,
        old_kv=kv[0] if remap else None,
        new_kv=kv[1] if remap else None,
        offsets=[0, w],
        cand_2w_offsets=[0, 2 * w],
        row_offsets=[0, w],
    )
