# SPDX-License-Identifier: Apache-2.0
"""JIT entries for cooperative beam selection and the standalone K1 tile merge."""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


class Kernel(NamedTuple):
    capacity: int
    launch: Callable


@cache_once
def _jit_selector(device, kind, dtype):
    # Amortize nvcc and TVM-FFI startup over the layouts of one selector.
    # A single binary serves every vocabulary size, pitch and beam width.
    if kind == "Trie":
        specs = [(0, False), (1, False), (2, False), (2, True)]
    else:
        specs = [
            (dtype, first, vec, partial)
            for first in (True, False)
            if first or dtype != torch.float16
            for vec in (1, 16 // dtype.itemsize)
            for partial in ((False, True) if vec > 1 and not first else (False,))
        ]
    wrappers = []
    for spec in specs:
        for table in (False, True):
            args = make_cpp_args(*spec, table)
            kernel = f"beam::{kind}<{args}>"
            for name in ("capacity", "run"):
                wrappers.append(("_".join([name, *args]), f"{kernel}::{name}"))
    return load_jit(
        "sampling_beam",
        kind,
        *make_cpp_args(dtype),
        cuda_files=[f"sampling/beam/{kind.lower()}_jit.cuh"],
        cuda_wrappers=wrappers,
    )


def _kernel(device, indirect, kind, *spec):
    dtype = torch.float32 if kind == "Trie" else spec[0]
    mod = _jit_selector(device, kind, dtype)
    suffix = "_".join(make_cpp_args(*spec, indirect))
    capacity = getattr(mod, f"capacity_{suffix}")(device.index)
    if capacity:
        return Kernel(capacity, getattr(mod, f"run_{suffix}"))
    return None


def trie_kernel(device, depth, sparse, indirect):
    return _kernel(device, indirect, "Trie", depth, sparse)


def vocab_kernel(device, dtype, vocab, aligned, first, indirect):
    vec = (4 if dtype == torch.float32 else 8) if aligned else 1
    return _kernel(device, indirect, "Vocab", dtype, first, vec, vocab % vec != 0)


@cache_once
def _jit_merge(device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare the beam tile reduction before CUDA graph capture")
    return load_jit(
        "sampling_beam_merge",
        cuda_files=["sampling/beam/merge.cuh"],
        cuda_wrappers=[("merge", "beam::merge_tile_stats")],
    ).merge


def merge_tile_pairs(stats, output):
    with torch.cuda.device(stats.device):
        _jit_merge(stats.device)(stats, output)
