# SPDX-License-Identifier: Apache-2.0
"""SM120 cooperative selection from the model batch's projection and tile stats."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, make_cpp_args
from sglang.kernels.ops.sampling._single_beam import (
    MAX_GROUPS,
    NUM_TILES,
    get_reduction_mode,
    group_tensors,
    load_single_beam_jit,
    projection_pair,
    valid,
)

if TYPE_CHECKING:
    from sglang.kernels.ops.sampling.mega_beam_select import CuteTrieSelection

_Csr = tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]


class _TrieMetadata(msgspec.Struct, frozen=True):
    source: torch.Tensor
    csr: _Csr | None
    ptr: torch.Tensor
    children: torch.Tensor
    slots: torch.Tensor | None
    rank: torch.Tensor | None
    codebook_size: int
    stride: int
    max_degree: int


def _compact_csr(c, csr):
    keys, offsets, values, _ = csr
    # A pair of int32s per 32 possible prefixes maps AB to its rank among
    # sorted keys. No search, host read or separate lookup launch in decode.
    rank = torch.zeros(((c * c + 31) // 32, 2), dtype=torch.int32, device=keys.device)
    word = keys.long() >> 5
    rank[:, 1].scatter_add_(0, word, (1 << (keys.long() & 31)).int())
    rank[:, 0].scatter_add_(0, word, torch.ones_like(keys, dtype=torch.int32))
    counts = rank[:, 0]
    counts.copy_(counts.cumsum(0, dtype=torch.int32) - counts)

    # Only the first of repeated children scores. Keep its physical slot:
    # duplicate positions still participate in -inf padding and tie order.
    starts = offsets[:-1].long()
    live = torch.ones_like(values, dtype=torch.bool)
    live[1:] = values[1:] != values[:-1]
    live[starts[starts < offsets[1:]]] = True
    prefix = torch.nn.functional.pad(live.cumsum(0, dtype=torch.int32), (1, 0))
    # Missing AB maps to a sentinel row with zero children.
    ptr = torch.nn.functional.pad(prefix[offsets.long()], (1, 0))
    raw = live.nonzero().flatten()
    bases = torch.repeat_interleave(
        starts.int(), ptr[2:] - ptr[1:-1], output_size=raw.numel()
    )
    return ptr, values[raw].int(), raw.int() - bases, rank


def build_single_trie_metadata(
    *,
    codebook_size: int,
    child_masks: torch.Tensor | None = None,
    sparse_csr: _Csr | None = None,
) -> _TrieMetadata | None:
    """Compact one immutable, validated trie level once, before serving."""
    c = codebook_size
    if not (1 < c <= 8192) or (child_masks is None) == (sparse_csr is None):
        return None
    source = child_masks if child_masks is not None else sparse_csr[0]
    if (
        not source.is_cuda
        or source.device.index != torch.cuda.current_device()
        or not current_arch().is_sm(12, 0)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if sparse_csr is not None:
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
        # The raw slot is used as an index into W * stride scratch. Check
        # bounds once, before building the rank table, even for a caller
        # outside the normal validated catalog loader. Empty rows are legal.
        lengths = offsets[1:].long() - offsets[:-1].long()
        bounded = (
            (offsets[0] == 0)
            & (offsets[-1].long() == values.numel())
            & ((lengths >= 0) & (lengths <= max_children)).all()
            & (keys[0] >= 0)
            & (keys[-1].long() < c * c)
            & (keys[1:] > keys[:-1]).all()
            & ((values >= 0) & (values < c)).all()
        )
        if not bounded.item():
            return None
        max_degree = max_children
        stride = max(32, 1 << max_children.bit_length())
        ptr, children, slots, rank = _compact_csr(c, sparse_csr)
    else:
        if (
            source.dtype != torch.bool
            or not source.is_contiguous()
            or source.shape not in ((c, c), (c * c, c))
            or source.numel() > 8192**2
        ):
            return None
        stride = c
        counts = source.sum(1, dtype=torch.int32)
        max_degree = counts.max().item()
        ptr = torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
        # Bound temporary nonzero coordinates, even for a full level.
        chunk = (1 << 22) // c
        children = torch.cat(
            [m.nonzero(as_tuple=True)[1].int() for m in source.split(chunk)]
        )
        slots = rank = None
    return _TrieMetadata(
        source, sparse_csr, ptr, children, slots, rank, c, stride, max_degree
    )


@cache_once
def _trie_module(final: bool, sparse: bool):
    args = make_cpp_args(final, sparse)
    return load_single_beam_jit(
        "single_beam_trie",
        *args,
        cuda_files=["sampling/single_beam_trie.cuh"],
        cuda_wrappers=[("select", f"single_beam::launch_trie<{args}>")],
    )


def try_select_single_trie(
    *,
    metadata: _TrieMetadata | None,
    leader_logits: torch.Tensor,
    leader_tile_stats: torch.Tensor,
    leader_rows: Sequence[int],
    tail_logits: torch.Tensor | None,
    tail_tile_stats: torch.Tensor | None,
    tail_starts: Sequence[int] | None,
    beam_widths: Sequence[int],
    cum_logprobs: torch.Tensor | Sequence[torch.Tensor],
    prefix_codes: torch.Tensor | Sequence[torch.Tensor],
    depth: int,
    codebook_size: int,
    token_start: int,
    final: bool,
    child_masks: torch.Tensor | None = None,
    sparse_csr: _Csr | None = None,
    req_to_token: torch.Tensor | None = None,
    kv_rows: torch.Tensor | Sequence[torch.Tensor] | None = None,
    kv_starts: Sequence[int] | None = None,
    kv_len: int = 0,
) -> CuteTrieSelection | None:
    """Return None before modifying KV on unsupported layouts.

    Supports SM120 groups of 2..2048 beams each, FP32 compact logits, packed
    statistics for 151936 tokens, dense D1 with one KV slot or final D2.
    """
    device = leader_logits.device
    c = codebook_size
    groups = len(beam_widths)
    if (
        metadata is None
        or metadata.codebook_size != c
        or metadata.source.device != device
        or device.index != torch.cuda.current_device()
        or (depth, final, kv_len) not in ((1, False, 1), (2, True, 0))
        or not 1 <= groups <= MAX_GROUPS
        or len(leader_rows) != groups
        or tail_starts is None
        or len(tail_starts) != groups
        or tail_logits is None
        or leader_logits.ndim != 2
        or tail_logits.ndim != 2
        or groups > leader_logits.shape[0]
        or leader_tile_stats is None
        or leader_tile_stats.shape != (len(leader_logits), NUM_TILES)
    ):
        return None
    sparse = sparse_csr is not None
    if sparse:
        if (
            not final
            or child_masks is not None
            or metadata.csr is None
            or any(a is not b for a, b in zip(metadata.csr[:3], sparse_csr[:3]))
            or metadata.csr[3] != sparse_csr[3]
        ):
            return None
    elif (
        child_masks is not metadata.source
        or metadata.csr is not None
        or child_masks.shape != (c**depth, c)
    ):
        return None
    # Pass the small group table by value. K1 views stay in their original
    # layout, while prefixes, cumulative scores and KV rows are group-major.
    offsets = [0]
    layout = []
    leaders = leader_logits.shape[0]
    rows = leaders + tail_logits.shape[0]
    if not final and (kv_starts is None or len(kv_starts) != groups):
        return None
    for i, width in enumerate(beam_widths):
        leader, tail = leader_rows[i], tail_starts[i]
        if not (
            1 < width <= 2048
            and 0 <= leader < leaders
            and 0 <= tail <= tail_logits.shape[0] - (width - 1)
        ):
            return None
        offsets.append(offsets[-1] + width)
        layout.extend((width, leader, leaders + tail, 0 if final else kv_starts[i]))
    w = offsets[-1]
    if w > rows:
        return None

    priors = group_tensors(cum_logprobs, beam_widths, device, torch.float32)
    prefixes = group_tensors(
        prefix_codes, beam_widths, device, torch.int64, tail=(depth,)
    )
    if priors is None or prefixes is None:
        return None
    if final:
        if req_to_token is not None or kv_rows is not None or kv_starts is not None:
            return None
        indices = ()
    else:
        indices = group_tensors(kv_rows, beam_widths, device, torch.int64)
        if (
            indices is None
            or req_to_token is None
            or req_to_token.ndim != 2
            or req_to_token.shape[0] < w
            or not valid(req_to_token, device, torch.int32, req_to_token.shape)
            or any(not 0 <= start < req_to_token.shape[1] for start in kv_starts)
        ):
            return None
    logits = projection_pair(leader_logits, tail_logits, rows, c, torch.float32, device)
    stats = projection_pair(
        leader_tile_stats, tail_tile_stats, rows, NUM_TILES, torch.int64, device
    )
    if logits is None or stats is None:
        return None
    mode = get_reduction_mode(device, False)
    if mode is None:
        return None
    module = _trie_module(final, sparse)
    if module is None:
        return None
    from sglang.kernels.ops.sampling.mega_beam_select import CuteTrieSelection

    out = CuteTrieSelection(
        tokens=prefixes[0].new_empty((w,)),
        parent_idx=prefixes[0].new_empty((w,)),
        cum_logprobs=priors[0].new_empty((w,)),
        prefix_codes=None if final else prefixes[0].new_empty((w, 2)),
        old_kv=None if final else req_to_token.new_empty((w, 1)),
        new_kv=None if final else req_to_token.new_empty((w, 1)),
        offsets=offsets,
        row_offsets=offsets,
    )
    # The first ceil(width / lower) rows may add up to "lower" padding
    # keys each, strictly fewer than 2 * width in total. Only the CSR code
    # lookup table still needs one int32 per original physical slot.
    key_stride = min(metadata.stride, metadata.max_degree + 2)
    words = groups * (2 + 4 * 2048) + w * key_stride
    if sparse:
        words += w * metadata.stride // 2
    try:
        scratch = prefixes[0].new_empty((words,))
    except torch.cuda.OutOfMemoryError:
        return None
    ok = module.select(
        logits,
        stats,
        prefixes,
        priors,
        metadata.ptr,
        metadata.children,
        metadata.slots,
        metadata.rank,
        None if sparse else child_masks.view(torch.uint8),
        req_to_token,
        indices,
        out.tokens,
        out.parent_idx,
        out.cum_logprobs,
        out.prefix_codes,
        out.old_kv,
        out.new_kv,
        scratch,
        metadata.stride,
        metadata.max_degree,
        layout,
        token_start,
        mode,
    )
    return out if ok else None
