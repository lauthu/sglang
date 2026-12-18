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
_MODES: dict[tuple[torch.device, bool], int | None] = {}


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


def _calibrate(device: torch.device, pack_tile_max: bool) -> int | None:
    from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats

    module = _probe_module()
    if module is None:
        return None

    # Three contraction choices at each of the thread, warp and CTA levels.
    # Use a private generator so enabling this path never perturbs sampling.
    gen = torch.Generator(device=device).manual_seed(1217)
    pairs = torch.rand(
        (512, NUM_TILES, 2), device=device, generator=gen, dtype=torch.float32
    )
    pairs[..., 0] = (pairs[..., 0] * 5).bfloat16().float()
    pairs[..., 1].mul_(127).add_(1)
    stats = pairs.view(torch.int64).squeeze(-1)
    ref = merge_tile_stats(stats, pack_tile_max=pack_tile_max)
    got = pairs.new_empty((27, len(stats), 2))
    module.probe(stats, got)
    matches = (
        (got.view(torch.int32) == ref[:, :2].view(torch.int32)).all(dim=(1, 2)).tolist()
    )
    return matches.index(True) if matches.count(True) == 1 else None


def get_reduction_mode(device: torch.device, pack_tile_max: bool) -> int | None:
    """Calibrate once per device outside capture. Fall back on any ambiguous result."""
    key = device, pack_tile_max
    if key not in _MODES:
        if not current_arch().is_sm(12, 0) or torch.cuda.is_current_stream_capturing():
            return None
        _MODES[key] = _calibrate(device, pack_tile_max)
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
