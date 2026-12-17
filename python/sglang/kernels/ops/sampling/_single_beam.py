# SPDX-License-Identifier: Apache-2.0
"""Match single-group CUDA decode reductions to the installed CuTe compiler."""

from __future__ import annotations

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

NUM_TILES = 1187
_MODES: dict[tuple[torch.device, bool], int | None] = {}


@cache_once
def _probe_module():
    return load_jit(
        "single_beam_probe",
        cuda_files=["sampling/single_beam_probe.cuh"],
        cuda_wrappers=[("probe", "single_beam::probe")],
    )


def _calibrate(device: torch.device, pack_tile_max: bool) -> int | None:
    from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats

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
    _probe_module().probe(stats, got)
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


def projection_pair(leader, tail, width, n, dtype, device) -> torch.Tensor | None:
    """Rejoin adjacent views of the same K1 allocation without a copy."""
    if (
        valid(leader, device, dtype, (1, n))
        and valid(tail, device, dtype, (width - 1, n))
        and leader.untyped_storage().data_ptr() == tail.untyped_storage().data_ptr()
        and tail.storage_offset() == leader.storage_offset() + n
    ):
        return leader.as_strided((width, n), (n, 1))
    return None
