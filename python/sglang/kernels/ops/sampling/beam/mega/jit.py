# SPDX-License-Identifier: Apache-2.0
"""JIT entries for cooperative beam selection and the standalone K1 tile merge."""

from __future__ import annotations

import logging
from typing import Callable, NamedTuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


class Kernel(NamedTuple):
    capacity: int
    launch: Callable


def _load_module(*args, **kwargs):
    # Cache an unavailable build in the same scope as the compiled module.
    # Device-specific occupancy checks and actual launches stay outside.
    try:
        return load_jit(*args, **kwargs)
    except (ImportError, OSError, RuntimeError):
        logging.getLogger(__name__).warning(
            "Cannot load beam JIT module %s", args, exc_info=True
        )
        return None


@cache_once
def _jit_selector():
    # Amortize nvcc and TVM-FFI startup over all trie layouts.
    specs = [(0, False), (1, False), (2, False), (2, True)]
    wrappers = []
    for spec in specs:
        args = make_cpp_args(*spec)
        kernel = f"beam::Trie<{args}>"
        for name in ("capacity", "run"):
            wrappers.append(("_".join([name, *args]), f"{kernel}::{name}"))
    return _load_module(
        "sampling_beam",
        "Trie",
        *make_cpp_args(torch.float32),
        cuda_files=["sampling/beam/trie_jit.cuh"],
        cuda_wrappers=wrappers,
    )


def trie_kernel(device, depth, sparse, use_beam_group_table):
    mod = _jit_selector()
    if mod is None:
        return None
    # Both layouts share run, but Trie can budget different CTA counts.
    suffix = "_".join(make_cpp_args(depth, sparse))
    capacity = getattr(mod, f"capacity_{suffix}")(device.index, use_beam_group_table)
    return Kernel(capacity, getattr(mod, f"run_{suffix}")) if capacity else None


@cache_once
def _jit_merge():
    return _load_module(
        "sampling_beam_merge",
        cuda_files=["sampling/beam/merge.cuh"],
        cuda_wrappers=[("merge", "beam::merge_tile_stats")],
    )


def _torch_merge(stats, output):
    """Finish deferred K1 rows without a compiler or a host synchronization."""
    rows, tiles = stats.shape
    # Bound the FP64 temporary to 8 MiB or one row. Preserve the shifted
    # representation so even a large common offset cannot erase the log mass.
    chunk = min(rows, max(1, (1 << 20) // tiles))
    work = stats.new_empty((chunk, tiles), dtype=torch.float64)
    for start in range(0, rows, chunk):
        packed_tile_stats = stats[start : start + chunk]
        peak, mass = packed_tile_stats.unsqueeze(-1).view(torch.float32).unbind(-1)
        maximum, log_mass = output[start : start + chunk].unbind(-1)
        torch.amax(peak, dim=1, out=maximum)
        terms = work[: len(packed_tile_stats)].copy_(peak)
        terms.sub_(maximum[:, None]).exp_().mul_(mass)
        log_mass.copy_(terms.sum(1).log_())
        log_mass.masked_fill_(maximum == -torch.inf, 0)


_tile_merges = {}


def prepare_tile_merge(device):
    """Resolve the fallback before any segment can commit KV updates."""
    if device not in _tile_merges:
        if torch.cuda.is_current_stream_capturing():
            # A cold capture cannot build a module. Leave eager warmup possible.
            return _torch_merge
        module = _jit_merge()
        _tile_merges[device] = _torch_merge if module is None else module.merge
    return _tile_merges[device]


def merge_tile_pairs(stats, output):
    with torch.cuda.device(stats.device):
        launch = prepare_tile_merge(stats.device)
        launch(stats, output)
