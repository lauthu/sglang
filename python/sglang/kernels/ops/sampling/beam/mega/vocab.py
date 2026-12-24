# SPDX-License-Identifier: Apache-2.0
"""Prepare and launch batched beam selection on native vocabulary logits."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from sglang.kernels.ops.sampling.beam.common import (
    BINS,
    INLINE_GROUPS,
    BeamProjection,
    CuteVocabSelection,
    KernelVariants,
    current_device,
    upload_records,
)

_MAX_DECODE_WIDTH = 256
_MAX_KV_REMAP_LEN = 256

_PREFILL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _vocab_kernel(device, dtype, vocab_size, aligned, first_step, indirect):
    from sglang.kernels.ops.sampling.beam.mega.jit import vocab_kernel

    return vocab_kernel(device, dtype, vocab_size, aligned, first_step, indirect)


_native = KernelVariants(_vocab_kernel)


def prepare_native_decode(device: torch.device, dtype: torch.dtype, vocab: int) -> bool:
    """Warm vocabulary decode kernels for contiguous and padded rows."""
    return prepare_vocab_selector(device, dtype, vocab, first_step=False)


def prepare_vocab_prefill(device: torch.device, dtype: torch.dtype, vocab: int) -> bool:
    """Warm the contiguous D0 layout before graph capture."""
    return prepare_vocab_selector(device, dtype, vocab, first_step=True)


def prepare_vocab_selector(
    device: torch.device, dtype: torch.dtype, vocab: int, *, first_step: bool = False
) -> bool:
    """Warm the layouts for a native prefill or decode before capture."""
    first = first_step
    device = current_device(torch.device(device))
    dtypes = _PREFILL_DTYPES if first else (torch.bfloat16, torch.float32)
    if dtype not in dtypes or not 8192 < vocab < 2**30:
        return False
    # Sliced heads can have a different pitch from the logical vocabulary.
    ready = _native.prepare(device, dtype, vocab, vocab % 16 == 0, first)
    if not first and vocab % 16:
        return _native.prepare(device, dtype, vocab, True, first) or ready
    return ready


def _prepared_kernel(logits, first, dynamic=False):
    if logits.ndim != 2 or logits.data_ptr() % 16:
        return None
    key = (
        logits.device,
        logits.dtype,
        logits.shape[1],
        logits.stride(0) % 16 == 0,
        first,
        dynamic,
    )
    return _native.modules.get(key)


def native_layout_ready(logits: torch.Tensor, *, first: bool = False) -> bool:
    """Check a prepared row layout without reading any device values."""
    return _prepared_kernel(logits, first) is not None


def try_select_vocab(
    *,
    leader_logits: torch.Tensor,
    tail_logits: torch.Tensor | None = None,
    first_step: bool = False,
    **inputs,
) -> CuteVocabSelection | None:
    """Check raw views for direct callers before selecting on native logits.

    Prefill uses contiguous rows. Decode accepts consecutive views including
    padded strides. Both need the matching row reduction prepared at startup.
    """
    projection = BeamProjection.from_views(
        leader_logits, tail_logits, first=first_step, allow_padded=True
    )
    if projection is None:
        return None
    return _select_vocab(projection=projection, first_step=first_step, **inputs)


def _select_vocab(
    *,
    projection: BeamProjection,
    beam_widths: Sequence[int],
    first_step: bool = False,
    final: bool = False,
    stop_token_ids: Sequence[torch.Tensor] | None = None,
    kv_len: int = 0,
    **inputs,
) -> CuteVocabSelection | None:
    """Check a segment of a validated batch. Stop lists must be sorted on device."""
    logits = projection.logits
    groups = len(beam_widths)
    dynamic = groups > INLINE_GROUPS
    module = _prepared_kernel(logits, first_step, dynamic)
    # EOS routing uses one CTA per group. Limit its serial KV loop.
    if (
        module is None
        or not 1 <= groups <= module.capacity
        or projection.leaders >= 2**31
        or (first_step and kv_len)
        or (not final and not 0 <= kv_len <= _MAX_KV_REMAP_LEN)
    ):
        return None
    if final:
        stop_token_ids = None
    if stop_token_ids is not None:
        if len(stop_token_ids) != groups:
            return None
        stop_token_ids = tuple(stop_token_ids)
    packed = projection.segment_args(
        beam_widths,
        first=first_step,
        dynamic=dynamic,
        native=True,
        stop_token_ids=stop_token_ids,
        kv_len=0 if final else kv_len,
        limits=(2, BINS) if first_step else (33, _MAX_DECODE_WIDTH),
        **inputs,
    )
    if packed is None:
        return None
    blocks = min(module.capacity // groups, max(32, max(beam_widths)))
    try:
        scratch = logits.new_empty((packed.vocab_words,), dtype=torch.int64)
        out = packed.outputs(stops=packed.has_stops)
    except torch.cuda.OutOfMemoryError:
        return None
    pitch = inputs["req_to_token"].shape[1] if packed.kv_len else 0
    launched = packed.launch(
        module,
        (blocks, groups),
        upload_records,
        out.tokens,
        out.parent_idx,
        out.cum_logprobs,
        out.num_survivors,
        out.old_kv,
        out.new_kv,
        scratch,
        pitch,
    )
    return out if launched else None
