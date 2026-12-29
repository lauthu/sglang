# SPDX-License-Identifier: Apache-2.0
"""JIT entries for cooperative beam selection and the standalone K1 tile merge."""

from __future__ import annotations

import logging
from typing import Callable, NamedTuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.sampling.beam.common import VECTOR_BYTES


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
def _jit_selector(kind, dtype):
    # Amortize nvcc and TVM-FFI startup over the layouts of one selector.
    # A single binary serves every vocabulary size, pitch and beam width.
    if kind == "Trie":
        specs = [(0, False), (1, False), (2, False), (2, True)]
    else:
        specs = [
            (dtype, first, vec, partial)
            for first in (True, False)
            if first or dtype != torch.float16
            for vec in (1, VECTOR_BYTES // dtype.itemsize)
            for partial in ((False, True) if vec > 1 and not first else (False,))
        ]
    wrappers = []
    for spec in specs:
        args = make_cpp_args(*spec)
        kernel = f"beam::{kind}<{args}>"
        for name in ("capacity", "run"):
            wrappers.append(("_".join([name, *args]), f"{kernel}::{name}"))
    return _load_module(
        "sampling_beam",
        kind,
        *make_cpp_args(dtype),
        cuda_files=[f"sampling/beam/{kind.lower()}_jit.cuh"],
        cuda_wrappers=wrappers,
    )


def _kernel(device, use_request_table, kind, *spec):
    dtype = torch.float32 if kind == "Trie" else spec[0]
    mod = _jit_selector(kind, dtype)
    if mod is None:
        return None
    # Both layouts share run, but Trie can budget different CTA counts.
    suffix = "_".join(make_cpp_args(*spec))
    capacity = getattr(mod, f"capacity_{suffix}")(device.index, use_request_table)
    return Kernel(capacity, getattr(mod, f"run_{suffix}")) if capacity else None


def trie_kernel(device, depth, sparse, use_request_table):
    return _kernel(device, use_request_table, "Trie", depth, sparse)


def vocab_kernel(device, dtype, vocab, aligned, first, use_request_table):
    vec = VECTOR_BYTES // dtype.itemsize if aligned else 1
    return _kernel(
        device, use_request_table, "Vocab", dtype, first, vec, vocab % vec != 0
    )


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
        words = stats[start : start + chunk]
        peak, mass = words.unsqueeze(-1).view(torch.float32).unbind(-1)
        maximum, log_mass = output[start : start + chunk].unbind(-1)
        torch.amax(peak, dim=1, out=maximum)
        terms = work[: len(words)].copy_(peak)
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
