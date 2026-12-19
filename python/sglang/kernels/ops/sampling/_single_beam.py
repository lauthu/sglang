# SPDX-License-Identifier: Apache-2.0
"""Shared beam output types, launch eligibility and reduction calibration."""

from __future__ import annotations

import logging
from functools import cache

import msgspec
import torch

from sglang.kernels.arch import current_arch

logger = logging.getLogger(__name__)

MAX_GROUPS = 8
NUM_TILES = 1187
_MODES: dict[tuple[torch.device, int, bool], int | None] = {}


class CuteTrieSelection(msgspec.Struct):
    """Batched trie selection outputs across groups."""

    tokens: torch.Tensor
    parent_idx: torch.Tensor
    cum_logprobs: torch.Tensor
    prefix_codes: torch.Tensor | None
    old_kv: torch.Tensor | None
    new_kv: torch.Tensor | None
    offsets: list[int]
    row_offsets: list[int]


class CuteVocabSelection(msgspec.Struct):
    """Batched unconstrained vocabulary beam selection outputs across groups."""

    tokens: torch.Tensor
    parent_idx: torch.Tensor
    cum_logprobs: torch.Tensor
    num_survivors: torch.Tensor | None
    fin_tokens: torch.Tensor | None
    fin_parent_idx: torch.Tensor | None
    fin_cum_logprobs: torch.Tensor | None
    num_finished: torch.Tensor | None
    old_kv: torch.Tensor | None
    new_kv: torch.Tensor | None
    offsets: list[int]
    cand_2w_offsets: list[int]
    row_offsets: list[int]


def num_tiles(vocab_size: int) -> int:
    return (vocab_size + 127) // 128


def supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(12, 0) or arch.is_sm(10, 0) or arch.is_sm(9, 0)


@cache
def _probe_module():
    from sglang.kernels.ops.sampling._cute_beam import ReductionProbe

    return ReductionProbe()


def _calibrate(device: torch.device, pack_tile_max: bool, n_tiles: int) -> int | None:
    from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats

    module = _probe_module()

    # Three contraction choices at each of the thread, warp and CTA levels.
    # Use a private generator so enabling this path never perturbs sampling.
    gen = torch.Generator(device=device).manual_seed(1217)
    pairs = torch.rand(
        (512, n_tiles, 2), device=device, generator=gen, dtype=torch.float32
    )
    pairs[..., 0] = (pairs[..., 0] * 5).bfloat16().float()
    pairs[..., 1].mul_(127).add_(1)
    # Isolate each reduction level, including when e.g. T=257 leaves just
    # one lane with a second tile and the final log would mask its rounding.
    # The last 128 rows still exercise full reductions.
    strides = (256, 1, 32)
    for level, stride in enumerate(strides):
        if stride < n_tiles:
            rows = pairs[level * 128 : (level + 1) * 128]
            rows[..., 0].fill_(float("-inf"))
            rows[..., 1].zero_()
            for tile in (0, stride):
                rows[:, tile].uniform_(generator=gen)
                rows[:, tile, 0] = rows[:, tile, 0].bfloat16().float()
                rows[:, tile, 1].add_(1)
    stats = pairs.view(torch.int64).squeeze(-1)
    ref = merge_tile_stats(stats, pack_tile_max=pack_tile_max)
    got = pairs.new_empty((27, len(stats), 2))
    module.probe(stats, got)
    matches = (
        (got.view(torch.int32) == ref[:, :2].view(torch.int32)).all(dim=(1, 2)).tolist()
    )
    # A reduction level that never sees two populated inputs cannot
    # distinguish contraction choices. Canonicalize only those trits.
    modes = [
        mode
        for mode, match in enumerate(matches)
        if match
        and all(
            n_tiles > stride or mode // 3**level % 3 == 0
            for level, stride in enumerate(strides)
        )
    ]
    return modes[0] if len(modes) == 1 else None


def get_reduction_mode(
    device: torch.device, pack_tile_max: bool, n_tiles: int = NUM_TILES
) -> int | None:
    """Calibrate per CuTe specialization outside capture."""
    key = device, n_tiles, pack_tile_max
    if key not in _MODES:
        if (
            not (0 < n_tiles <= 2**24)
            or not supported_arch()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        from cutlass.base_dsl.common import DSLBaseError

        try:
            _MODES[key] = _calibrate(device, pack_tile_max, n_tiles)
        except (DSLBaseError, ImportError, OSError, RuntimeError) as exc:
            # Calibration only touches temporary tensors, never a live KV table.
            logger.warning("Could not calibrate beam reduction for %s: %s", key, exc)
            _MODES[key] = None
    return _MODES[key]


def is_reduction_ready(
    device: torch.device, *, pack_tile_max: bool, n_tiles: int
) -> bool:
    """Check the startup calibration without launching a probe on the forward path."""
    return _MODES.get((device, n_tiles, pack_tile_max)) is not None


def valid(tensor, device, dtype, shape) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.shape == shape
        and tensor.is_contiguous()
    )


def group_tensors(value, widths, device, dtype, tail=()):
    """Validate one view per group without packing disjoint CUDA allocations."""
    if isinstance(value, torch.Tensor):
        if not valid(value, device, dtype, (sum(widths), *tail)):
            return None
        return value.split(widths) if len(widths) > 1 else (value,)
    if value is None or len(value) != len(widths):
        return None
    if not all(
        valid(t, device, dtype, (w, *tail)) for t, w in zip(value, widths, strict=True)
    ):
        return None
    return tuple(value)


def projection_pair(
    leader, tail, width, n, dtype, device, *, allow_padded=False
) -> torch.Tensor | None:
    """Rejoin consecutive leader and tail views without copying padding.

    The native LM head can pad each row to a multiple of 64. K1 tile stats
    and compact logits always use the logical width as the row stride.
    """
    if not isinstance(leader, torch.Tensor) or leader.ndim != 2:
        return None
    pitch = leader.stride(0)
    if pitch < n or (pitch != n and not allow_padded):
        return None
    rows = leader.shape[0]
    if (
        isinstance(tail, torch.Tensor)
        and leader.shape[1] == n
        and tail.shape == (width - rows, n)
        and leader.device == tail.device == device
        and leader.dtype == tail.dtype == dtype
        and leader.stride() == tail.stride() == (pitch, 1)
        and leader.untyped_storage().data_ptr() == tail.untyped_storage().data_ptr()
        and tail.storage_offset() == leader.storage_offset() + rows * pitch
    ):
        return leader.as_strided((width, n), (pitch, 1))
    return None
