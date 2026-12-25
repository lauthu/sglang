# SPDX-License-Identifier: Apache-2.0
"""Immutable trie indices for Mega beam selection."""

from __future__ import annotations

import msgspec
import torch

from sglang.kernels.ops.sampling.beam.common import (
    MAX_DECODE_CODES,
    MAX_ROOT_CODES,
    supported_arch,
)

_Csr = tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
_MAX_DENSE_CHILDREN = 8192**2


class _TrieMetadata(msgspec.Struct, frozen=True):
    source: torch.Tensor
    csr: _Csr | None
    ptr: torch.Tensor
    children: torch.Tensor
    rank: torch.Tensor | None
    codebook_size: int
    max_degree: int
    depth: int


def _compact_csr(c, csr, live):
    keys, offsets, values, _ = csr
    # A pair of int32s per 32 possible prefixes maps AB to its rank among
    # sorted keys. No search, host read or separate lookup launch in decode.
    rank = torch.zeros(((c * c + 31) // 32, 2), dtype=torch.int32, device=keys.device)
    word = keys.long() >> 5
    rank[:, 1].scatter_add_(0, word, (1 << (keys.long() & 31)).int())
    rank[:, 0].scatter_add_(0, word, torch.ones_like(keys, dtype=torch.int32))
    counts = rank[:, 0]
    counts.copy_(counts.cumsum(0, dtype=torch.int32) - counts)

    # The original sparse mask scatters into the same C-wide row as a
    # dense mask. Deduplicate sorted children within each prefix only.
    live[1:] |= values[1:] != values[:-1]
    prefix = torch.nn.functional.pad(live.cumsum(0, dtype=torch.int32), (1, 0))
    # Missing AB maps to a sentinel row with zero children.
    ptr = torch.nn.functional.pad(prefix[offsets.long()], (1, 0))
    return ptr, values[live].int(), rank


def build_trie_metadata(
    *,
    codebook_size: int,
    child_masks: torch.Tensor | None = None,
    sparse_csr: _Csr | None = None,
) -> _TrieMetadata | None:
    """Build one CUDA level before capture. Dense masks have shape [C**depth, C].

    Root C is 2..16384, decode C is 2..8192. D2 also accepts sorted CSR
    with at most C² prefixes and fewer than 16384 entries per row before
    deduplication. Dense masks must fit int32 indexing and the index budget.
    """
    c = codebook_size
    root = child_masks is not None and child_masks.shape == (1, c)
    if (child_masks is None) == (sparse_csr is None) or not 1 < c <= (
        MAX_ROOT_CODES if root else MAX_DECODE_CODES
    ):
        return None
    source = child_masks if child_masks is not None else sparse_csr[0]
    if (
        not source.is_cuda
        or source.device.index != torch.cuda.current_device()
        or not supported_arch()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if sparse_csr is not None:
        depth = 2
        keys, offsets, values, max_children = sparse_csr
        if (
            any(
                t.ndim != 1
                or t.device != source.device
                or t.dtype not in (torch.int16, torch.int32, torch.int64)
                for t in sparse_csr[:3]
            )
            or not 0 < keys.numel() <= c * c
            or offsets.numel() != keys.numel() + 1
            or values.numel() >= 2**31
            or not 0 < max_children < 16384
        ):
            return None
        # The maximum degree bounds the launch scratch allocation. Verify
        # it even for callers outside the catalog loader. Empty rows are legal.
        lengths = offsets[1:].long() - offsets[:-1].long()
        # Mark row starts before checking order. The sentinel also handles
        # empty trailing rows. Never index with unchecked offsets.
        live = torch.zeros(values.numel() + 1, dtype=torch.bool, device=source.device)
        live[offsets.long().clamp(0, values.numel())] = True
        live = live[:-1]
        bounded = (
            (offsets[0] == 0)
            & (offsets[-1].long() == values.numel())
            & ((lengths >= 0) & (lengths <= max_children)).all()
            & (keys[0] >= 0)
            & (keys[-1].long() < c * c)
            & (keys[1:] > keys[:-1]).all()
            & ((values >= 0) & (values < c)).all()
            & (live[1:] | (values[1:] >= values[:-1])).all()
        )
        if not bounded.item():
            return None
        max_degree = min(max_children, c)
        ptr, children, rank = _compact_csr(c, sparse_csr, live)
    else:
        shapes = ((1, c), (c, c), (c * c, c))
        if (
            source.dtype != torch.bool
            or not source.is_contiguous()
            or source.shape not in shapes
            or source.numel() >= 2**31
        ):
            return None
        depth = shapes.index(source.shape)
        counts = source.sum(1, dtype=torch.int32)
        ptr = torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
        # Bound the additional index by actual children. A sparse catalog
        # with C=512 can still arrive as a 128 MiB dense D2 mask.
        max_degree, nnz = torch.stack((counts.max(), ptr[-1])).tolist()
        if nnz > _MAX_DENSE_CHILDREN:
            return None
        children = ptr.new_empty((nnz,))
        # Bound temporary nonzero coordinates, even for a full level.
        offset = 0
        for chunk in source.split((1 << 22) // c):
            cols = chunk.nonzero(as_tuple=True)[1]
            children[offset : offset + cols.numel()].copy_(cols)
            offset += cols.numel()
        if root:
            # A root is one row. Append masked codes in physical order so
            # D0 can read precisely the first W - degree padding slots.
            children = torch.cat([children, (~source[0]).nonzero().flatten().int()])
        rank = None
    return _TrieMetadata(source, sparse_csr, ptr, children, rank, c, max_degree, depth)
