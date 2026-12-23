# SPDX-License-Identifier: Apache-2.0
"""Prepare and launch batched beam selection on native vocabulary logits."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import cache

import torch

from sglang.kernels.ops.gemm.beam.tiles import LM_HEAD_TILE_N, num_tiles
from sglang.kernels.ops.sampling.beam.common import (
    INLINE_GROUPS,
    BeamProjection,
    CuteVocabSelection,
    current_device,
    upload_records,
    valid,
)
from sglang.kernels.ops.sampling.beam.mega.layout import VocabArgs
from sglang.kernels.ops.sampling.beam.radix import BINS, STATE_SIZE

_MAX_DECODE_WIDTH = 256
_MAX_KV_REMAP_LEN = 256

_PREFILL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NATIVE_KERNELS = {}


def _vocab_kernel(dtype, device, vocab_size, aligned, first_step):
    """Specialize on the logical vocabulary, including the last valid token."""
    import cutlass

    from sglang.kernels.ops.sampling.beam.mega.vocab_kernel import VocabKernel

    element = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float16: cutlass.Float16,
        torch.float32: cutlass.Float32,
    }[dtype]
    # Match the Triton vector loads even when the logical tail is partial.
    vec = 4 if dtype == torch.float32 else 8
    return VocabKernel(
        element,
        vocab_size=vocab_size,
        first_step=first_step,
        vec=vec if aligned else 1,
        pack=2 if torch.cuda.get_device_capability(device)[0] >= 10 else 1,
        partial_vector=aligned and vocab_size % vec != 0,
    )


def prepare_native_decode(device: torch.device, dtype: torch.dtype, vocab: int) -> bool:
    """Warm vocabulary decode kernels for contiguous and padded rows."""
    return _prepare_native(device, dtype, vocab, first=False)


def prepare_vocab_prefill(device: torch.device, dtype: torch.dtype, vocab: int) -> bool:
    """Warm the contiguous D0 layout before graph capture."""
    return _prepare_native(device, dtype, vocab, first=True)


def _prepare_native(device, dtype, vocab, *, first):
    device = current_device(torch.device(device))
    dtypes = _PREFILL_DTYPES if first else (torch.bfloat16, torch.float32)
    if (
        dtype not in dtypes
        or not 8192 < vocab < 2**30
        or device is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    # Sliced heads can have a different pitch from the logical vocabulary.
    ready = _warm_native(device, dtype, vocab, vocab % 16 == 0, first)
    if not first and vocab % 16:
        return _warm_native(device, dtype, vocab, True, first) or ready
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
    return _NATIVE_KERNELS.get(key)


def native_layout_ready(logits: torch.Tensor, *, first: bool = False) -> bool:
    """Check a prepared row layout without reading any device values."""
    return _prepared_kernel(logits, first) is not None


@cache
def _warm_native(device, dtype, vocab, aligned, first):
    from sglang.kernels.ops.sampling.beam.launch import compile_beam

    try:
        kernel = _vocab_kernel(dtype, device, vocab, aligned, first)
    except (ImportError, OSError, RuntimeError):
        logging.getLogger(__name__).warning(
            "Could not prepare Mega vocab", exc_info=True
        )
        return False
    # Native rows keep 64 values per lane live. Budget for two resident CTAs per SM.
    for dynamic in (False, True):
        count = VocabArgs.HEADER + 1 if dynamic else VocabArgs.COUNT
        module = compile_beam(
            kernel.mega_beam_vocab_kernel, count, device, min_blocks_per_mp=2
        )
        if module is None:
            if not dynamic:
                return False
            # A failed table specialization still permits smaller launches.
            continue
        _NATIVE_KERNELS[device, dtype, vocab, aligned, first, dynamic] = module
    return True


def try_select_vocab(
    *,
    leader_logits: torch.Tensor,
    tail_logits: torch.Tensor | None = None,
    first_step: bool = False,
    native_decode: bool | None = None,
    **inputs,
) -> CuteVocabSelection | None:
    """Check raw views for direct callers before selecting on native logits.

    Prefill uses contiguous rows. Decode accepts consecutive views including
    padded strides. Both need the matching row reduction prepared at startup.
    """
    # Older native callers pass this flag explicitly. Never reinterpret a tiled request.
    if (
        (native_decode is not None and native_decode != (not first_step))
        or inputs.pop("leader_tile_stats", None) is not None
        or inputs.pop("tail_tile_stats", None) is not None
    ):
        return None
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
    packed = projection.segment_args(
        VocabArgs,
        beam_widths,
        first=first_step,
        dynamic=dynamic,
        native=True,
        kv_len=0 if final else kv_len,
        limits=(2, BINS) if first_step else (33, _MAX_DECODE_WIDTH),
        **inputs,
    )
    if packed is None:
        return None
    params = packed.params
    blocks = min(module.capacity // groups, max(32, max(beam_widths)))
    device = logits.device
    if final:
        stop_token_ids = None
    if stop_token_ids is not None:
        if len(stop_token_ids) != groups:
            return None
        stop_token_ids = tuple(stop_token_ids)
    vocab = logits.shape[1]
    tiles = num_tiles(vocab)
    workspace = 0
    stops = False
    for i, width in enumerate(beam_widths):
        base = i * VocabArgs.STRIDE
        if first_step:
            params[base + VocabArgs.TAIL] = projection.leaders
        target = width
        if stop_token_ids is not None:
            ids = stop_token_ids[i]
            if not isinstance(ids, torch.Tensor) or ids.numel() >= 2**31:
                return None
            if ids.numel():
                if not valid(ids, device, torch.int64, (ids.numel(),)):
                    return None
                params[base + VocabArgs.STOP_COUNT] = ids.numel()
                params[base + VocabArgs.STOPS] = ids.data_ptr()
                stops = True
                target *= 2
        parents = 1 if first_step else width
        if not target <= parents * vocab < 2**31 or target > BINS:
            return None
        # Record byte offsets until the full workspace size is known.
        params[base + VocabArgs.SCRATCH] = 8 * workspace
        count = parents * tiles
        capacity = max(count, LM_HEAD_TILE_N * min(count, target))
        workspace += capacity + parents + BINS + STATE_SIZE
        if not first_step:
            # Keep raw tie breakers for the tile and token cutoffs.
            workspace += (capacity + BINS + 1) // 2

    # Keys are reused between tile and token rounds. Two independent int32
    # histogram sets occupy STATE_SIZE words in the int64 scratch buffer.
    params[VocabArgs.TOTAL_WIDTH] = packed.offsets[-1]
    params[VocabArgs.LOGIT_PITCH] = logits.stride(0)
    try:
        scratch = logits.new_empty((workspace,), dtype=torch.int64)
        out = packed.outputs(stops=stops)
    except torch.cuda.OutOfMemoryError:
        return None
    scratch_addr = scratch.data_ptr()
    for i in range(groups):
        params[i * VocabArgs.STRIDE + VocabArgs.SCRATCH] += scratch_addr
    return out if packed.launch(module, (blocks, groups), upload_records) else None
