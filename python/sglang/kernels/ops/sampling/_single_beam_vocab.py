# SPDX-License-Identifier: Apache-2.0
"""Cooperative vocabulary selection for independent prefill or decode groups."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from itertools import accumulate

import torch

from sglang.kernels.jit.utils import cache_once, make_cpp_args
from sglang.kernels.ops.sampling._single_beam import (
    MAX_GROUPS,
    NUM_TILES,
    get_reduction_mode,
    group_tensors,
    load_single_beam_jit,
    num_tiles,
    projection_pair,
    supported_arch,
    valid,
)
from sglang.kernels.ops.sampling.mega_vocab_select import (
    CuteVocabSelection,
    compute_vocab_row_stats,
)

logger = logging.getLogger(__name__)

_BINS = 2048
_STATE_WORDS = 4 + 6 * _BINS
_PREFILL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NATIVE_READY: set[tuple[torch.device, torch.dtype, int]] = set()
_RAW_MODES: dict[tuple[torch.device, torch.dtype], int | None] = {}


@cache_once
def _module(dtype: torch.dtype, default_vocab: bool, first: bool, native: bool = False):
    args = make_cpp_args(dtype, default_vocab, first, native)
    wrappers = [("select", f"single_beam::select_vocab<{args}>")]
    if first:
        wrappers.append(("probe", f"single_beam::raw_probe<{make_cpp_args(dtype)}>"))
    if native:
        wrappers.append(
            ("probe_norm", f"single_beam::probe_norm<{make_cpp_args(dtype)}>")
        )
    return load_single_beam_jit(
        "single_beam_vocab",
        *args,
        cuda_files=["sampling/single_beam_vocab.cuh"],
        cuda_wrappers=wrappers,
    )


@cache_once
def prepare_native_decode(
    device: torch.device, dtype: torch.dtype, vocab: int, row_logsumexp
) -> bool:
    """Check the installed Triton reduction once before serving this model."""
    if (
        dtype not in (torch.bfloat16, torch.float32)
        or not 8192 < vocab < 2**30
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or device.index != torch.cuda.current_device()
        or not supported_arch()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False

    module = _module(dtype, vocab == NUM_TILES * 128, False, True)
    if module is None:
        return False
    try:
        gen = torch.Generator(device=device).manual_seed(1218)
        rows = min(96, (1 << 24) // vocab)
        if rows < 16:
            return False
        x = torch.randn((rows, vocab), generator=gen, device=device, dtype=dtype)
        x[0].fill_(-torch.inf)
        x[1::3].mul_(7)
        x[2::3].sub_(10)
        x[2::3, 0] = 0
        ref = torch.stack(row_logsumexp(x), dim=1)
        actual = torch.empty_like(ref)
        module.probe_norm(x, actual)
        passed = torch.equal(actual.view(torch.int32), ref.view(torch.int32))
    except (OSError, RuntimeError) as exc:
        logger.warning("Could not check beam row reduction on %s: %s", device, exc)
        return False
    if passed:
        _NATIVE_READY.add((device, dtype, vocab))
    else:
        logger.warning(
            "Beam row reduction differs from Triton on %s (%s, V=%d)",
            device,
            dtype,
            vocab,
        )
    return passed


def _calibrate_raw(module, device, dtype) -> int | None:
    # Isolate lane, warp, serial tile accumulation and CTA contraction. The
    # last three use exactly representable input sums of three, so only the
    # merge between the two maxima can round differently across FMA modes.
    gen = torch.Generator(device=device).manual_seed(1218)
    rows = 512
    x = torch.full((4, rows, 9 * 128), -torch.inf, dtype=dtype, device=device)
    x[0, :, 0] = 0
    x[0, :, 32].uniform_(0, 1, generator=gen)
    x[0, :, 64].uniform_(1, 2, generator=gen)
    for level, stride in enumerate((1, 8 * 128, 128), 1):
        for col in (0, stride):
            value = torch.rand((rows, 1), device=device, dtype=dtype, generator=gen)
            x[level, :, col : col + 96 : 32] = value
    x = x.flatten(0, 1)
    ref = compute_vocab_row_stats(x)[:, :2]
    got = torch.empty((3, len(x), 2), dtype=torch.float32, device=device)
    module.probe(x, got)
    matches = (got.view(torch.int32) == ref.view(torch.int32)).view(3, 4, -1)
    flags = matches.all(dim=2).T.tolist()
    mode = 0
    for level, multiplier in enumerate((1, 2, 6, 18)):
        # The lane update has only one multiply, hence two choices.
        valid_modes = flags[level][:2] if level == 0 else flags[level]
        if valid_modes.count(True) != 1:
            return None
        mode += multiplier * valid_modes.index(True)
    return mode


def _raw_mode(module, device, dtype):
    key = device, dtype
    if key not in _RAW_MODES:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            _RAW_MODES[key] = _calibrate_raw(module, device, dtype)
        except (OSError, RuntimeError) as exc:
            logger.warning(
                "Could not calibrate vocabulary prefill for %s: %s", key, exc
            )
            _RAW_MODES[key] = None
    return _RAW_MODES[key]


def prepare_vocab_prefill(
    device: torch.device, dtype: torch.dtype = torch.float32
) -> bool:
    """Build and calibrate on the worker's current device before scheduling."""
    device = torch.device(device)
    if (
        device.type != "cuda"
        or dtype not in _PREFILL_DTYPES
        or not torch.cuda.is_available()
        or device.index not in (None, torch.cuda.current_device())
        or not supported_arch()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    module = _module(dtype, False, True)
    return module is not None and _raw_mode(module, device, dtype) is not None


def try_select_single_vocab(
    *,
    leader_logits: torch.Tensor,
    leader_tile_stats: torch.Tensor | None = None,
    leader_rows: Sequence[int],
    tail_logits: torch.Tensor | None = None,
    tail_tile_stats: torch.Tensor | None = None,
    tail_starts: Sequence[int] | None = None,
    beam_widths: Sequence[int],
    cum_logprobs: torch.Tensor | Sequence[torch.Tensor],
    first_step: bool = False,
    native_decode: bool = False,
    final: bool = False,
    stop_token_ids: Sequence[torch.Tensor] | None = None,
    req_to_token: torch.Tensor | None = None,
    kv_rows: torch.Tensor | Sequence[torch.Tensor] | None = None,
    kv_starts: Sequence[int] | None = None,
    kv_len: int = 0,
) -> CuteVocabSelection | None:
    """Use one parent per prefill request or adjacent BF16 K1 decode views.

    Native decode consumes ordinary model logits and preserves the original
    row_logsumexp reduction. Tiled decode consumes unmerged K1 statistics.
    Only sorted, device-resident stop lists are used. Unsupported calls return
    None without modifying the KV table.
    """
    groups = len(beam_widths)
    if (
        not 1 <= groups <= MAX_GROUPS
        or len(leader_rows) != groups
        or any(not 1 < width <= (_BINS if first_step else 256) for width in beam_widths)
        or leader_logits.ndim != 2
        or groups > leader_logits.shape[0]
        or not leader_logits.is_cuda
        or leader_logits.device.index != torch.cuda.current_device()
        or not supported_arch()
    ):
        return None
    device = leader_logits.device
    leaders, vocab = leader_logits.shape
    if not 2 <= vocab < 2**31 or leaders >= 2**31:
        return None
    if native_decode and (
        first_step
        or leader_tile_stats is not None
        or tail_tile_stats is not None
        or leader_logits.dtype not in (torch.bfloat16, torch.float32)
        or leader_logits.data_ptr() % 16
        or any(width <= 32 for width in beam_widths)
        or (device, leader_logits.dtype, vocab) not in _NATIVE_READY
    ):
        return None
    tiles = num_tiles(vocab)
    offsets = list(accumulate(beam_widths, initial=0))
    w = offsets[-1]
    parents = [1] * groups if first_step else beam_widths
    if first_step:
        # D0 must replay the raw-logit reduction. K1 summaries follow a
        # different reduction tree and can change the scores by a few ULPs.
        logits, stats = leader_logits, None
        if (
            kv_len
            or leader_tile_stats is not None
            or tail_tile_stats is not None
            or logits.dtype not in _PREFILL_DTYPES
            or not logits.is_contiguous()
        ):
            return None
        tail_starts = [0] * groups
    else:
        if (
            tail_starts is None
            or len(tail_starts) != groups
            or tail_logits is None
            or tail_logits.ndim != 2
        ):
            return None
        tails = tail_logits.shape[0]
        if not w <= leaders + tails < 2**31 or any(
            not 0 <= tail <= tails - (width - 1)
            for width, tail in zip(beam_widths, tail_starts, strict=True)
        ):
            return None
        logits = projection_pair(
            leader_logits,
            tail_logits,
            leaders + tails,
            vocab,
            leader_logits.dtype if native_decode else torch.bfloat16,
            device,
        )
        if logits is None:
            return None
        stats = None
        if not native_decode:
            stats = projection_pair(
                leader_tile_stats,
                tail_tile_stats,
                leaders + tails,
                tiles,
                torch.int64,
                device,
            )
            if stats is None or leader_tile_stats.shape[0] != leaders:
                return None
    # The scheduler keeps per-group tensors alive on the launch stream.
    # Pass them by reference to avoid packing them in separate GPU kernels.
    cum = group_tensors(cum_logprobs, parents, device, torch.float32)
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
            if not isinstance(ids, torch.Tensor) or ids.numel() >= 2**31:
                return None
            if ids.numel():
                if not valid(ids, device, torch.int64, (ids.numel(),)):
                    return None
                stop_lengths[i] = ids.numel()
                stops.append(ids)
    # The CUDA kernel reads individual logits and aligned float2 statistics.
    # A partial last tile needs no extra row padding or vector alignment.
    if logits.data_ptr() % logits.element_size() or (
        stats is not None and stats.data_ptr() % 8
    ):
        return None
    layout = []
    workspace = groups * (_BINS + _STATE_WORDS + (tiles if first_step else 0))
    for i, width in enumerate(beam_widths):
        count = parents[i] * tiles
        target = width * (2 if stop_lengths[i] else 1)
        if (
            not 0 <= leader_rows[i] < leaders
            or not target <= parents[i] * vocab < 2**31
            or target > _BINS
        ):
            return None
        capacity = max(count, 128 * min(count, target))
        workspace += capacity + parents[i]
        if native_decode:
            workspace += (capacity + _BINS + 1) // 2
        layout.extend(
            (
                width,
                leader_rows[i],
                tail_starts[i],
                stop_lengths[i],
                kv_starts[i] if remap else 0,
            )
        )
    module = _module(
        logits.dtype,
        not first_step and vocab == NUM_TILES * 128,
        first_step,
        native_decode,
    )
    if module is None:
        return None
    if first_step:
        mode = _raw_mode(module, device, logits.dtype)
    elif native_decode:
        mode = 0
    else:
        mode = get_reduction_mode(device, True, tiles)
    if mode is None:
        return None

    # Keys are reused between the tile and token rounds. The workspace also
    # holds winners, per-row norms and two independent int32 histogram sets.
    n = 3 * w if stops else w
    try:
        scratch = logits.new_empty((workspace,), dtype=torch.int64)
        out = scratch.new_empty((2 * n + 2 * groups,))
        scores = cum[0].new_empty((n,))
        kv = req_to_token.new_empty((2, w, kv_len)) if remap else None
    except torch.cuda.OutOfMemoryError:
        # The coordinator can retry smaller segments until launch. A failed
        # kernel may already have modified KV, so its errors must propagate.
        return None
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
        row_offsets=list(range(groups + 1)) if first_step else offsets,
    )
