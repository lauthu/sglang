# SPDX-License-Identifier: Apache-2.0
"""Cooperative selection from the model batch's projected logits."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from functools import cache

import msgspec
import torch

from sglang.kernels.ops.sampling._cute_beam_radix import BINS, BLOCK, STATE_SIZE
from sglang.kernels.ops.sampling._single_beam import (
    MAX_GROUPS,
    CuteTrieSelection,
    get_reduction_mode,
    group_tensors,
    projection_pair,
    supported_arch,
    valid,
)
from sglang.kernels.ops.sampling._single_trie_norm import (
    TRIE_CHUNK_SIZE,
    trie_norm_ready,
)

logger = logging.getLogger(__name__)

_Csr = tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
# The state contains int32 bins, and each winner takes one int64.
_GROUP_WORDS = STATE_SIZE // 2 + BINS
_MAX_DENSE_CHILDREN = 8192**2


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
    root = child_masks is not None and child_masks.shape == (1, c)
    if (child_masks is None) == (sparse_csr is None) or not 1 < c <= (
        16384 if root else 8192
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
            or source.shape not in ((1, c), (c, c), (c * c, c))
            or source.numel() >= 2**31
        ):
            return None
        stride = c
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
        slots = rank = None
    return _TrieMetadata(
        source, sparse_csr, ptr, children, slots, rank, c, stride, max_degree
    )


_DECODE_KERNELS = {}


def _trie_module(
    device: torch.device,
    final: bool,
    sparse: bool,
    truncate: bool = False,
    *,
    prepared_only: bool = False,
    retain_logits: bool = False,
):
    key = device, final, sparse, truncate, retain_logits
    if key in _DECODE_KERNELS:
        return _DECODE_KERNELS[key]
    # Calibration of the row reduction alone does not warm the selector.
    # A cold capture must not compile or disable subsequent eager launches.
    if prepared_only or torch.cuda.is_current_stream_capturing():
        return None

    from sglang.kernels.ops.sampling._cute_beam import compile_beam
    from sglang.kernels.ops.sampling._cute_beam_trie import TrieDecode

    pack = 2 if torch.cuda.get_device_capability(device)[0] >= 10 else 1
    op = TrieDecode(final, sparse, truncate, pack if retain_logits else 0)
    _DECODE_KERNELS[key] = compile_beam(op.single_trie_kernel, op.NUM_PARAMS, device)
    return _DECODE_KERNELS[key]


def prepare_trie_decode(
    device: torch.device,
    *,
    final: bool,
    sparse: bool,
    max_degree: int,
    width: int | None,
    retain_logits: bool = False,
) -> bool:
    """Warm only the decode variants reachable by this trie and beam width."""
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or not supported_arch()
        or torch.cuda.is_current_stream_capturing()
        or (sparse and not final)
    ):
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.index != torch.cuda.current_device():
        return False
    # The raw top-k pass disappears entirely for a wide beam. Variable
    # widths can cross the maximum degree, so prepare both in that case.
    small, large = (2, BINS) if width is None else (width, width)
    ready = False
    for truncate in {small < max_degree, large < max_degree}:
        module = _trie_module(
            device, final, sparse, truncate, retain_logits=retain_logits
        )
        if module is not None and module.capacity >= 1:
            ready = True
    return ready


@cache
def _trie_prefill_module(device: torch.device):
    from sglang.kernels.ops.sampling._cute_beam import compile_beam
    from sglang.kernels.ops.sampling._cute_beam_trie import TriePrefill

    op = TriePrefill()
    return compile_beam(op.single_trie_prefill_kernel, op.NUM_PARAMS, device)


def _addresses(tensors):
    return [0 if t is None else t.data_ptr() for t in tensors]


def _scratch_addresses(scratch, groups, num_keys):
    # Private per launch. State is in int32 words, winners and keys in uint64.
    state = scratch.data_ptr()
    winners = state + groups * STATE_SIZE * 4
    keys = winners + groups * BINS * 8
    return [state, winners, keys, keys + num_keys * 8]


_PREFILL_CALIBRATION: dict[tuple[torch.device, int], bool] = {}


def _supports_prefill_tree(device: torch.device, vocab_size: int) -> bool:
    if not 2048 <= vocab_size <= 2**21:
        return False
    props = torch.cuda.get_device_properties(device)
    blocks = props.multi_processor_count * (
        props.max_threads_per_multi_processor // 512
    )
    return vocab_size <= 255 * 512 or (vocab_size + 8191) // 8192 <= blocks


def _probe_trie_prefill(device: torch.device, vocab_size: int) -> bool:
    # No model data or catalog is needed. The only valid code has logit and
    # prior zero, so the first returned score exposes the entire LSE, before
    # subtraction from a nonzero logit can hide rounding differences.
    mask = torch.tensor([[True, False]], device=device)
    metadata = build_single_trie_metadata(codebook_size=2, child_masks=mask)
    if metadata is None:
        return False
    gen = torch.Generator(device=device).manual_seed(1218)
    prior = torch.zeros(1, device=device, dtype=torch.float32)
    matches = []
    # Bound temporary logits to 16 MiB. Include both ordinary rows and rows
    # whose exp sum is near one, where log rounding hides fewer differences.
    chunk = min(8, (4 << 20) // vocab_size)
    for first in range(0, 16, chunk):
        x = torch.randn(
            (min(chunk, 16 - first), vocab_size),
            device=device,
            dtype=torch.float32,
            generator=gen,
        )
        if first >= 8:
            x.sub_(math.log(vocab_size) + 1)
        x[1::2, ::7] = -torch.inf
        x[:, 0] = 0
        for i in range(len(x)):
            # Exactly the same 256-thread tree and JIT instantiation as D0.
            # Beam width only affects candidate selection and output ranking.
            out = _try_select_prefill(metadata, x, [i], [2], prior, 0, False)
            if out is None:
                return False
            ref = prior - torch.logsumexp(x[i : i + 1], dim=-1)
            matches.append(
                out.cum_logprobs[:1].view(torch.int32) == ref.view(torch.int32)
            )
    return bool(torch.cat(matches).all().item())


def prepare_trie_prefill(device: torch.device, vocab_size: int) -> bool:
    """Admit D0 only when its FP32 reduction matches this PyTorch installation."""
    if (
        not isinstance(device, torch.device)
        or device.type != "cuda"
        or not isinstance(vocab_size, int)
    ):
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.index != torch.cuda.current_device():
        return False
    key = device, vocab_size
    if key not in _PREFILL_CALIBRATION:
        if (
            not supported_arch()
            or torch.cuda.is_current_stream_capturing()
            or not _supports_prefill_tree(device, vocab_size)
        ):
            return False
        try:
            _PREFILL_CALIBRATION[key] = _probe_trie_prefill(device, vocab_size)
        except (OSError, RuntimeError) as exc:
            logger.warning("Could not calibrate trie prefill on %s: %s", device, exc)
            _PREFILL_CALIBRATION[key] = False
    return _PREFILL_CALIBRATION[key]


def _try_select_prefill(
    metadata,
    leader_logits,
    leader_rows,
    beam_widths,
    cum_logprobs,
    token_start,
    final,
):
    device = leader_logits.device
    c = metadata.codebook_size
    groups = len(beam_widths)
    rows, columns = leader_logits.shape
    if (
        not valid(metadata.source, device, torch.bool, (1, c))
        or not 2048 <= columns <= 2**21
        or not 0 <= metadata.max_degree <= c
        or not valid(leader_logits, device, torch.float32, (rows, columns))
        or rows * columns >= 2**31
        or columns <= c
        or columns < token_start + c
    ):
        return None
    offsets = [0]
    for width, leader in zip(beam_widths, leader_rows, strict=True):
        if not (1 < width <= BINS and 0 <= leader < rows):
            return None
        offsets.append(offsets[-1] + width)
    priors = group_tensors(cum_logprobs, [1] * groups, device, torch.float32)
    if priors is None:
        return None
    module = _trie_prefill_module(device)
    blocks = max((min(c, BINS) + 31) // 32, (columns + 8191) // 8192)
    if module is None or blocks * groups > module.capacity:
        return None
    # Small roots can leave most SMs idle during the full vocabulary max.
    # Aim for eight loads per thread, up to the 64 CTAs used by a full
    # root. Extra blocks do not change the ATen exp-sum tree or admission.
    blocks = max(
        blocks, min(BINS // 32, (columns + 2047) // 2048, module.capacity // groups)
    )

    w = offsets[-1]
    try:
        out = CuteTrieSelection(
            tokens=leader_logits.new_empty((w,), dtype=torch.int64),
            parent_idx=leader_logits.new_empty((w,), dtype=torch.int64),
            cum_logprobs=leader_logits.new_empty((w,)),
            prefix_codes=(
                None if final else leader_logits.new_empty((w, 1), dtype=torch.int64)
            ),
            old_kv=None,
            new_kv=None,
            offsets=offsets,
            row_offsets=list(range(groups + 1)),
        )
        scratch = out.tokens.new_empty((groups * (_GROUP_WORDS + c + BLOCK),))
    except torch.cuda.OutOfMemoryError:
        return None
    params = _addresses(
        (
            leader_logits,
            metadata.children,
            metadata.source,
            out.tokens,
            out.parent_idx,
            out.cum_logprobs,
            out.prefix_codes,
        )
    )
    params.extend(_scratch_addresses(scratch, groups, groups * c))
    params.extend((columns, c, metadata.max_degree, token_start))
    for i in range(groups):
        params.extend(
            (priors[i].data_ptr(), leader_rows[i], beam_widths[i], offsets[i])
        )
    params.extend([0] * ((MAX_GROUPS - groups) * 4))
    module.launch(params, (blocks, groups))
    return out


def try_select_single_trie(
    *,
    metadata: _TrieMetadata | None,
    leader_logits: torch.Tensor,
    vocab_logits: torch.Tensor | None = None,
    leader_tile_stats: torch.Tensor | None = None,
    leader_rows: Sequence[int],
    tail_logits: torch.Tensor | None = None,
    tail_tile_stats: torch.Tensor | None = None,
    tail_starts: Sequence[int] | None = None,
    beam_widths: Sequence[int],
    cum_logprobs: torch.Tensor | Sequence[torch.Tensor],
    prefix_codes: torch.Tensor | Sequence[torch.Tensor] | None = None,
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
    prepared_only: bool = False,
) -> CuteTrieSelection | None:
    """Return None before modifying KV on unsupported layouts.

    D0 uses full FP32 logits calibrated by prepare_trie_prefill. D1
    (one KV slot) and final D2 consume K1 BF16 logits or packed tile stats.
    """
    device = leader_logits.device
    c = codebook_size
    groups = len(beam_widths)
    if (
        metadata is None
        or metadata.codebook_size != c
        or not 1 < c <= (16384 if depth == 0 else 8192)
        or not 0 < metadata.stride <= 16384
        or not 0 <= metadata.max_degree <= metadata.stride
        or metadata.source.device != device
        or device.index != torch.cuda.current_device()
        or not 1 <= groups <= MAX_GROUPS
        or len(leader_rows) != groups
        or leader_logits.ndim != 2
        or groups > leader_logits.shape[0]
        or not 0 <= token_start <= 2**31 - 1 - c
    ):
        return None
    if depth == 0:
        if (
            child_masks is not metadata.source
            or sparse_csr is not None
            or not _PREFILL_CALIBRATION.get((device, leader_logits.shape[1]), False)
            or any(
                t is not None
                for t in (
                    vocab_logits,
                    leader_tile_stats,
                    tail_logits,
                    tail_tile_stats,
                    tail_starts,
                    req_to_token,
                    kv_rows,
                    kv_starts,
                )
            )
            or kv_len
        ):
            return None
        return _try_select_prefill(
            metadata,
            leader_logits,
            leader_rows,
            beam_widths,
            cum_logprobs,
            token_start,
            final,
        )
    if (
        (depth, final, kv_len) not in ((1, False, 1), (2, True, 0))
        or tail_starts is None
        or len(tail_starts) != groups
        or tail_logits is None
        or tail_logits.ndim != 2
    ):
        return None
    sparse = sparse_csr is not None
    if sparse:
        if (
            not final
            or child_masks is not None
            or metadata.csr is None
            or metadata.stride % 2
            or any(a is not b for a, b in zip(metadata.csr[:3], sparse_csr[:3]))
            or metadata.csr[3] != sparse_csr[3]
        ):
            return None
    elif (
        child_masks is not metadata.source
        or metadata.csr is not None
        or metadata.stride != c
        or not valid(child_masks, device, torch.bool, (c**depth, c))
    ):
        return None
    # Pass the small group table by value. K1 views stay in their original
    # layout, while prefixes, cumulative scores and KV rows are group-major.
    offsets = [0]
    leaders = leader_logits.shape[0]
    rows = leaders + tail_logits.shape[0]
    if not final and (kv_starts is None or len(kv_starts) != groups):
        return None
    for i, width in enumerate(beam_widths):
        leader, tail = leader_rows[i], tail_starts[i]
        if not (
            1 < width <= BINS
            and 0 <= leader < leaders
            and 0 <= tail <= tail_logits.shape[0] - (width - 1)
        ):
            return None
        offsets.append(offsets[-1] + width)
    w = offsets[-1]
    retain = vocab_logits is not None
    chunks = 0
    if retain:
        if (
            leader_tile_stats is not None
            or tail_tile_stats is not None
            or vocab_logits.ndim != 2
            or min(c, min(beam_widths)) <= 32
        ):
            return None
        columns = vocab_logits.shape[1]
        if (
            not trie_norm_ready(device, columns)
            or not valid(vocab_logits, device, torch.bfloat16, (rows, columns))
            or vocab_logits.data_ptr() % 16
        ):
            return None
        stats = vocab_logits
        chunks = (columns + TRIE_CHUNK_SIZE - 1) // TRIE_CHUNK_SIZE
    else:
        # Low-level callers may still supply the compact projection's
        # per-tile statistics. Serving uses the retained BF16 path.
        if (
            leader_tile_stats is None
            or leader_tile_stats.ndim != 2
            or leader_tile_stats.shape[0] != leaders
        ):
            return None
        columns = leader_tile_stats.shape[1]
        stats = projection_pair(
            leader_tile_stats, tail_tile_stats, rows, columns, torch.int64, device
        )
    if (
        w > rows
        or columns == 0
        or rows * max(c, chunks if retain else columns) >= 2**31
    ):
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
            or any(
                not 0 <= start < min(req_to_token.shape[1], 2**31)
                for start in kv_starts
            )
        ):
            return None
    logits = projection_pair(leader_logits, tail_logits, rows, c, torch.float32, device)
    if logits is None or stats is None:
        return None
    mode = 0 if retain else get_reduction_mode(device, False, columns)
    if mode is None or not 0 <= mode < 27:
        return None
    module = _trie_module(
        device,
        final,
        sparse,
        min(beam_widths) < metadata.max_degree,
        prepared_only=prepared_only,
        retain_logits=retain,
    )
    if module is None or module.capacity < groups:
        return None

    # The first ceil(width / lower) rows may add up to "lower" padding
    # keys each, strictly fewer than 2 * width in total. The retained
    # projection encodes the code itself and needs no CSR lookup buffer.
    row_stride = c if retain else metadata.stride
    key_stride = min(row_stride, metadata.max_degree + 2)
    words = groups * _GROUP_WORDS + w * key_stride
    if sparse and not retain:
        words += w * metadata.stride // 2
    try:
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
        raw_words = (w * key_stride + groups * BINS + 1) // 2 if retain else 0
        scratch = prefixes[0].new_empty((words + w * chunks + raw_words,))
    except torch.cuda.OutOfMemoryError:
        return None
    params = _addresses(
        (
            logits,
            stats,
            metadata.ptr,
            metadata.children,
            metadata.slots,
            metadata.rank,
            child_masks,
            req_to_token,
            out.tokens,
            out.parent_idx,
            out.cum_logprobs,
            out.prefix_codes,
            out.old_kv,
            out.new_kv,
        )
    )
    params.extend(_scratch_addresses(scratch, groups, w * key_stride))
    pitch = 0 if final else req_to_token.shape[1]
    params.extend((pitch, c, row_stride, key_stride, token_start, mode, columns))
    # One pair of FP32 values per chunk and a raw logit per candidate
    # and winner. Keep all transient buffers in the same allocation.
    if retain:
        norms = scratch.data_ptr() + words * 8
        raw = norms + w * chunks * 8
        params.extend((raw, raw + w * key_stride * 4, norms))
    else:
        params.extend((0, 0, 0))
    for i in range(groups):
        params.extend(
            (
                prefixes[i].data_ptr(),
                priors[i].data_ptr(),
                0 if final else indices[i].data_ptr(),
                beam_widths[i],
                leader_rows[i],
                leaders + tail_starts[i],
                0 if final else kv_starts[i],
                offsets[i],
            )
        )
    params.extend([0] * ((MAX_GROUPS - groups) * 8))
    module.launch(params, (module.capacity // groups, groups))
    return out
