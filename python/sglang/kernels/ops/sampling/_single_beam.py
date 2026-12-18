# SPDX-License-Identifier: Apache-2.0
"""Match cooperative CUDA decode reductions to the installed CuTe compiler."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)

MAX_GROUPS = 8
NUM_TILES = 1187
_MODES: dict[tuple[torch.device, int, bool], int | None] = {}


def num_tiles(vocab_size: int) -> int:
    return (vocab_size + 127) // 128


def supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(12, 0) or arch.is_sm(10, 0) or arch.is_sm(9, 0)


def load_single_beam_jit(name, *args, **kwargs):
    # Each module factory caches an unavailable build as well as a success.
    # A launch may write KV, so only handle failures before calling the kernel.
    try:
        return load_jit(name, *args, **kwargs)
    except (OSError, RuntimeError) as exc:
        logger.warning("Could not load %s, using default beam selection: %s", name, exc)
        return None


@cache_once
def _probe_module():
    return load_single_beam_jit(
        "single_beam_probe",
        cuda_files=["sampling/single_beam_probe.cuh"],
        cuda_wrappers=[("probe", "single_beam::probe")],
    )


def _calibrate(device: torch.device, pack_tile_max: bool, n_tiles: int) -> int | None:
    from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats

    module = _probe_module()
    if module is None:
        return None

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
        try:
            _MODES[key] = _calibrate(device, pack_tile_max, n_tiles)
        except (OSError, RuntimeError) as exc:
            # Calibration only touches temporary tensors, never a live KV table.
            logger.warning("Could not calibrate beam reduction for %s: %s", key, exc)
            _MODES[key] = None
    return _MODES[key]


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


def projection_pair(leader, tail, width, n, dtype, device) -> torch.Tensor | None:
    """Rejoin adjacent views of the same K1 allocation without a copy."""
    if (
        isinstance(leader, torch.Tensor)
        and leader.ndim == 2
        and valid(leader, device, dtype, (leader.shape[0], n))
        and valid(tail, device, dtype, (width - leader.shape[0], n))
        and leader.untyped_storage().data_ptr() == tail.untyped_storage().data_ptr()
        and tail.storage_offset() == leader.storage_offset() + leader.numel()
    ):
        return leader.as_strided((width, n), (n, 1))
    return None
