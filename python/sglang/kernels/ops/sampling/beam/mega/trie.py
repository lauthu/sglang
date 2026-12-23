# SPDX-License-Identifier: Apache-2.0
"""Host-side preparation and launch of batched trie beam selection."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import cache

import torch

from sglang.kernels.ops.sampling.beam.common import (
    BLOCK,
    INLINE_GROUPS,
    BeamProjection,
    CuteTrieSelection,
    current_device,
    group_tensors,
    projection_pair,
    upload_records,
    valid,
)
from sglang.kernels.ops.sampling.beam.mega.layout import TrieDecodeArgs as Decode
from sglang.kernels.ops.sampling.beam.mega.layout import TriePrefillArgs as Prefill
from sglang.kernels.ops.sampling.beam.radix import BINS, STATE_SIZE
from sglang.kernels.ops.sampling.beam.trie_metadata import (
    _Csr,
    _TrieMetadata,
)

logger = logging.getLogger(__name__)

# The state contains int32 bins, and each winner takes one int64.
_GROUP_WORDS = STATE_SIZE // 2 + BINS

_DECODE_KERNELS = {}


def _trie_module(
    device: torch.device,
    final: bool,
    sparse: bool,
    *,
    indirect: bool = False,
    prepared_only: bool = False,
):
    key = device, final, sparse, indirect
    if key in _DECODE_KERNELS:
        return _DECODE_KERNELS[key]
    # A cold capture must not compile or disable subsequent eager launches.
    if prepared_only or torch.cuda.is_current_stream_capturing():
        return None

    from sglang.kernels.ops.sampling.beam.launch import compile_beam
    from sglang.kernels.ops.sampling.beam.mega.persistent import PersistentTrie

    op = PersistentTrie(final, sparse)
    count = Decode.HEADER + 2 if indirect else Decode.COUNT
    # The descriptor lookup and request loop otherwise cost a resident
    # block per SM on H100 and B200. Use actual occupancy for the grid.
    module = compile_beam(
        op.decode, count, device, min_blocks_per_mp=4 if indirect else 0
    )
    _DECODE_KERNELS[key] = module
    return module


def prepare_trie_decode(
    device: torch.device,
    *,
    final: bool,
    sparse: bool,
) -> bool:
    """Warm inline and descriptor decode kernels independently of beam width."""
    device = current_device(device)
    if (
        device is None
        or (sparse and not final)
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    modules = [
        _trie_module(device, final, sparse, indirect=indirect)
        for indirect in (False, True)
    ]
    return any(module is not None and module.capacity >= 1 for module in modules)


@cache
def _trie_prefill_module(device: torch.device, dynamic: bool):
    from sglang.kernels.ops.sampling.beam.launch import compile_beam
    from sglang.kernels.ops.sampling.beam.mega.trie_kernel import TriePrefill

    op = TriePrefill()
    count = Prefill.HEADER + 1 if dynamic else Prefill.COUNT
    return compile_beam(op.mega_beam_trie_prefill_kernel, count, device)


def _scratch_addresses(scratch, groups, num_keys):
    # Private per launch. State is in int32 words, winners and keys in uint64.
    state = scratch.data_ptr()
    winners = state + groups * STATE_SIZE * 4
    keys = winners + groups * BINS * 8
    return state, winners, keys, keys + num_keys * 8


_PREFILL_DEVICES: set[torch.device] = set()


def prepare_trie_prefill(device: torch.device, vocab_size: int) -> bool:
    """Precompile both root argument layouts before capture."""
    if (
        not isinstance(device, torch.device)
        or not isinstance(vocab_size, int)
        or not 2048 <= vocab_size <= 2**21
    ):
        return False
    device = current_device(device)
    if device is None or torch.cuda.is_current_stream_capturing():
        return False
    try:
        if _trie_prefill_module(device, False) is None:
            return False
        _trie_prefill_module(device, True)
    except (OSError, RuntimeError) as exc:
        logger.warning("Could not prepare trie prefill on %s: %s", device, exc)
        return False
    _PREFILL_DEVICES.add(device)
    return True


def _team_offsets(widths: Sequence[int], capacity: int) -> Sequence[int]:
    """Reserve one CTA per team. Divide the rest by estimated work."""
    if len(widths) >= capacity:
        return range(capacity + 1)
    total = sum(widths)
    remaining = capacity - len(widths)
    starts = [0]
    cumulative = 0
    for index, weight in enumerate(widths, 1):
        cumulative += weight
        starts.append(index + remaining * cumulative // total)
    return starts


def _launch_trie(module, grid, packed, metadata, token_start, final, team_offsets=None):
    """Allocate the output views and private scratch for one cooperative launch."""
    params, layout = packed.params, packed.layout
    w, groups = packed.offsets[-1], len(packed.offsets) - 1
    depth, c = metadata.depth, metadata.codebook_size
    if depth:
        # The first ceil(width / lower) rows may add up to "lower" padding
        # keys each, strictly fewer than 2 * width in total. Compact candidates
        # and winners each need a separate 32-bit raw logit to break score ties.
        key_stride = min(c, metadata.max_degree + 2)
        params[Decode.KEY_STRIDE] = key_stride
        num_keys = w * key_stride
        extra_words = (num_keys + groups * BINS + 1) // 2
    else:
        num_keys, extra_words = groups * c, groups * BLOCK
    try:
        out = packed.outputs(prefix_width=0 if final else depth + 1)
        scratch = out.tokens.new_empty(
            (groups * _GROUP_WORDS + num_keys + extra_words,)
        )
    except torch.cuda.OutOfMemoryError:
        return None

    params[layout.CHILDREN] = metadata.children.data_ptr()
    state, winners, keys, extra = _scratch_addresses(scratch, groups, num_keys)
    params[layout.STATE] = state
    params[layout.WINNERS] = winners
    params[layout.KEYS] = keys
    if depth:
        params[Decode.RAW] = extra
        params[Decode.RAW_WINNERS] = extra + num_keys * 4
    else:
        params[Prefill.PARTIAL] = extra
    params[layout.CODEBOOK_SIZE] = metadata.codebook_size
    params[layout.TOKEN_START] = token_start
    return out if packed.launch(module, grid, upload_records, team_offsets) else None


def _try_select_prefill(metadata, packed, token_start, final):
    logits, params = packed.logits, packed.params
    device = logits.device
    c = metadata.codebook_size
    groups = len(packed.offsets) - 1
    rows, vocab_size = logits.shape
    if (
        not valid(metadata.source, device, torch.bool, (1, c))
        or not 2048 <= vocab_size <= 2**21
        or not 0 <= metadata.max_degree <= c
        or not valid(logits, device, torch.float32, (rows, vocab_size))
        or rows * vocab_size >= 2**31
        or vocab_size <= c
        or vocab_size < token_start + c
    ):
        return None
    module = _trie_prefill_module(device, groups > INLINE_GROUPS)
    # Rank 32 winners per block. Each block also publishes one pair of
    # vocabulary partials, so the final reduction can cover up to BLOCK CTAs.
    needed = (min(c, BINS) + 31) // 32
    if module is None or needed * groups > module.capacity:
        return None
    target = min(BINS // 32, (vocab_size + 8 * BLOCK - 1) // (8 * BLOCK))
    blocks = max(needed, min(target, module.capacity // groups))

    params[Prefill.MASK] = metadata.source.data_ptr()
    params[Prefill.VOCAB_SIZE] = vocab_size
    params[Prefill.MAX_DEGREE] = metadata.max_degree
    grid = blocks, groups
    return _launch_trie(module, grid, packed, metadata, token_start, final)


def try_select_trie(
    *,
    metadata: _TrieMetadata | None,
    leader_logits: torch.Tensor,
    leader_tile_stats: torch.Tensor | None = None,
    tail_logits: torch.Tensor | None = None,
    tail_tile_stats: torch.Tensor | None = None,
    depth: int,
    codebook_size: int,
    child_masks: torch.Tensor | None = None,
    sparse_csr: _Csr | None = None,
    prepared_only: bool = False,
    **inputs,
) -> CuteTrieSelection | None:
    """Validate a direct caller's catalog and K1 views before group selection."""
    c = codebook_size
    if (
        metadata is None
        or depth != metadata.depth
        or c != metadata.codebook_size
        or not 1 < c <= (16384 if depth == 0 else 8192)
        or not 0 <= metadata.max_degree <= c
        or leader_logits.ndim != 2
    ):
        return None
    device = leader_logits.device
    if metadata.csr is None:
        if (
            child_masks is not metadata.source
            or sparse_csr is not None
            or not valid(child_masks, device, torch.bool, (c**metadata.depth, c))
        ):
            return None
    elif (
        child_masks is not None
        or sparse_csr is None
        or len(sparse_csr) != 4
        or metadata.csr[3] != sparse_csr[3]
        or any(a is not b for a, b in zip(metadata.csr[:3], sparse_csr[:3]))
    ):
        return None

    stats = None
    if depth == 0:
        if any(
            t is not None for t in (leader_tile_stats, tail_logits, tail_tile_stats)
        ):
            return None
    else:
        tiles = leader_tile_stats
        if tiles is None or tiles.ndim != 2 or tiles.size(0) != leader_logits.size(0):
            return None
        if tiles.dtype != torch.int64 or tiles.device != device:
            return None
        stats = projection_pair(tiles, tail_tile_stats)
        if (
            stats is None
            or tail_logits is None
            or tail_logits.ndim != 2
            or tail_tile_stats.size(0) != tail_logits.size(0)
        ):
            return None
    projection = BeamProjection.from_views(
        leader_logits,
        tail_logits,
        c if depth else None,
        torch.float32,
        first=depth == 0,
        tile_stats=stats,
    )
    if projection is None:
        return None
    return _select_trie(
        metadata=metadata, projection=projection, prepared_only=prepared_only, **inputs
    )


def _select_trie(
    *,
    metadata: _TrieMetadata,
    projection: BeamProjection,
    beam_widths: Sequence[int],
    prefix_codes: torch.Tensor | Sequence[torch.Tensor] | None = None,
    token_start: int,
    final: bool,
    kv_len: int = 0,
    prepared_only: bool = True,
    **inputs,
) -> CuteTrieSelection | None:
    """Select one segment. All row indices refer to the full projection."""
    logits = projection.logits
    device = logits.device
    c, depth = metadata.codebook_size, metadata.depth
    groups = len(beam_widths)
    # The launch views can address at most INT32_MAX state words.
    if groups * STATE_SIZE >= 2**31:
        return None
    if metadata.source.device != device or not 0 <= token_start <= 2**31 - 1 - c:
        return None
    # Equal teams can be represented by a rectangular grid. Inline records
    # avoid a host-to-device copy when the argument buffer can hold them.
    indirect = groups > INLINE_GROUPS or (
        depth > 0 and groups > 1 and min(beam_widths) != max(beam_widths)
    )
    stats = projection.tile_stats
    if depth == 0:
        if kv_len or device not in _PREFILL_DEVICES:
            return None
    elif (depth, final, kv_len) not in ((1, False, 1), (2, True, 0)) or stats is None:
        return None
    packed = projection.segment_args(
        Decode if depth else Prefill,
        beam_widths,
        first=depth == 0,
        limits=(2, BINS),
        dynamic=indirect,
        kv_len=kv_len,
        **inputs,
    )
    if packed is None:
        return None
    if depth == 0:
        return _try_select_prefill(metadata, packed, token_start, final)

    tiles_per_row = stats.shape[1]
    if (
        not 0 < tiles_per_row <= 2**24
        or logits.size(0) * max(c, tiles_per_row) >= 2**31
    ):
        return None
    prefixes = group_tensors(
        prefix_codes, beam_widths, device, torch.int64, tail=(depth,)
    )
    if prefixes is None:
        return None
    module = _trie_module(
        device,
        final,
        metadata.csr is not None,
        prepared_only=prepared_only,
        indirect=indirect,
    )
    if module is None or module.capacity < (1 if indirect else groups):
        return None

    params = packed.params
    params[Decode.STATS] = stats.data_ptr()
    params[Decode.PTR] = metadata.ptr.data_ptr()
    if metadata.rank is not None:
        params[Decode.RANK] = metadata.rank.data_ptr()
    params[Decode.TILES_PER_ROW] = tiles_per_row
    for i, prefix in enumerate(prefixes):
        params[i * Decode.STRIDE + Decode.PREFIX] = prefix.data_ptr()
    teams = None
    if indirect:
        teams = _team_offsets(beam_widths, module.capacity)
        grid = module.capacity, 1
    else:
        grid = module.capacity // groups, groups
    return _launch_trie(module, grid, packed, metadata, token_start, final, teams)
