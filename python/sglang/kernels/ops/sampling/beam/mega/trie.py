# SPDX-License-Identifier: Apache-2.0
"""Host-side preparation and launch of batched trie beam selection."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from sglang.kernels.ops.gemm.beam.tiles import num_tiles
from sglang.kernels.ops.sampling.beam.common import (
    MAX_BEAM_WIDTH,
    MAX_DECODE_CODES,
    MAX_INLINE_REQUESTS,
    MAX_ROOT_CODES,
    MAX_WINNERS,
    RADIX_STATE_INTS,
    THREADS_PER_CTA,
    TRIE_DECODE_STEPS,
    BeamProjection,
    CuteTrieSelection,
    KernelVariants,
    current_device,
    projection_pair,
    request_tensors,
    trie_workspace_words,
    valid,
)
from sglang.kernels.ops.sampling.beam.trie_metadata import (
    _Csr,
    _TrieMetadata,
)

_MIN_ROOT_VOCAB, _MAX_ROOT_VOCAB = 2048, 2**21
_MIN_DECODE_CTAS = 64
_MAX_TILES_PER_ROW = num_tiles(2**31 - 1)


@KernelVariants
def _trie_module(device, depth, sparse, use_request_table):
    from sglang.kernels.ops.sampling.beam.mega.jit import trie_kernel

    return trie_kernel(device, depth, sparse, use_request_table)


def prepare_trie_decode(device: torch.device, *, final: bool, sparse: bool) -> bool:
    """Query both decode capacities independently of beam width."""
    return prepare_trie_selector(device, depth=2 if final else 1, sparse=sparse)


def prepare_trie_prefill(device: torch.device, vocab_size: int) -> bool:
    """Prepare both root CTA budgets before capture."""
    return prepare_trie_selector(device, vocab_size)


def prepare_trie_selector(
    device: torch.device,
    vocab_size: int | None = None,
    *,
    depth: int = 0,
    sparse: bool = False,
) -> bool:
    """Warm SM90/100/120 kernels before capture. D0 needs 2048 <= V <= 2**21.

    D1 is dense. D2 accepts dense or CSR. Decode builds are width independent.
    """
    if depth not in (0, 1, 2) or (sparse and depth != 2):
        return False
    if depth == 0 and (
        not isinstance(device, torch.device)
        or not isinstance(vocab_size, int)
        or not _MIN_ROOT_VOCAB <= vocab_size <= _MAX_ROOT_VOCAB
    ):
        return False
    return _trie_module.prepare(
        current_device(device), depth, sparse, allow_table_only=depth > 0
    )


def _cta_group_offsets(widths: Sequence[int], capacity: int) -> Sequence[int]:
    """Partition the grid by beam width, with at least one CTA per group.

    Above capacity each CTA processes one request at a time and claims
    further requests from the shared queue.
    """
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


def _launch_trie(
    module,
    blocks,
    packed,
    metadata,
    token_start,
    final,
    cta_group_offsets=None,
    *,
    stats=None,
    kv=None,
):
    """Allocate the output views and private scratch for one cooperative launch."""
    w, num_requests = packed.offsets[-1], len(packed.offsets) - 1
    depth, c = metadata.depth, metadata.codebook_size
    words = trie_workspace_words(num_requests, w, c, metadata.max_degree, depth == 0)
    try:
        out = packed.outputs(prefix_width=0 if final else depth + 1)
        # One int64[words] allocation shared by the launch until stream completion.
        scratch = out.tokens.new_empty((words,))
    except torch.cuda.OutOfMemoryError:
        return None

    index = metadata.rank if depth else metadata.source
    launched = packed.launch(
        module,
        blocks,
        stats,
        metadata.ptr,
        metadata.children,
        index,
        kv,
        out.tokens,
        out.parent_idx,
        out.cum_logprobs,
        out.prefix_codes,
        out.old_kv,
        out.new_kv,
        scratch,
        c,
        metadata.max_degree,
        token_start,
        cta_group_offsets=cta_group_offsets,
    )
    return out if launched else None


def _try_select_prefill(metadata, packed, token_start, final):
    logits = packed.logits
    device = logits.device
    c = metadata.codebook_size
    num_requests = len(packed.offsets) - 1
    rows, vocab_size = logits.shape
    if (
        not valid(metadata.source, device, torch.bool, (1, c))
        or not _MIN_ROOT_VOCAB <= vocab_size <= _MAX_ROOT_VOCAB
        or not 0 <= metadata.max_degree <= c
        or not valid(logits, device, torch.float32, (rows, vocab_size))
        or rows * vocab_size >= 2**31
        or vocab_size <= c
        or vocab_size < token_start + c
    ):
        return None
    module = _trie_module(
        device,
        0,
        False,
        use_request_table=num_requests > MAX_INLINE_REQUESTS,
        prepared_only=True,
    )
    # Cover every root winner even if the vocabulary reduction needs fewer CTAs.
    per_cta = THREADS_PER_CTA // 8  # rank_root assigns eight lanes per winner.
    needed = (min(c, MAX_WINNERS) + per_cta - 1) // per_cta
    if module is None or needed * num_requests > module.capacity:
        return None
    # Keep the reference FP32 partitioning at eight logits per thread.
    step = 8 * THREADS_PER_CTA
    target = min(MAX_WINNERS // per_cta, (vocab_size + step - 1) // step)
    blocks = max(needed, min(target, module.capacity // num_requests))

    return _launch_trie(module, blocks, packed, metadata, token_start, final)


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
    """Select W=2..2048 per request on SM90/100/120. Serving requires W,C > 32.

    D0 takes contiguous FP32 [R,V] with 2048 <= V <= 2**21, 2 <= C <= 16384,
    V > C, token_start+C <= V and R*V < 2**31. Each request needs at least
    ceil(min(C,2048)/32) resident CTAs.

    D1/D2 take adjacent FP32 [R,C] views (2 <= C <= 8192) and packed int64
    tile stats [R,T] with 1 <= T <= 2**24 and R*max(C,T) < 2**31. R counts
    physical rows. D1 remaps one KV slot. D2 is final and accepts dense or CSR.
    """
    c = codebook_size
    if (
        metadata is None
        or depth != metadata.depth
        or c != metadata.codebook_size
        or not 1 < c <= (MAX_ROOT_CODES if depth == 0 else MAX_DECODE_CODES)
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
    """Select a segment of the full projection with the shapes in try_select_trie."""
    logits = projection.logits
    device = logits.device
    c, depth = metadata.codebook_size, metadata.depth
    num_requests = len(beam_widths)
    # The launch views can address at most INT32_MAX int32 state elements.
    if num_requests * RADIX_STATE_INTS >= 2**31:
        return None
    if metadata.source.device != device or not 0 <= token_start <= 2**31 - 1 - c:
        return None
    stats = projection.tile_stats
    if depth == 0:
        if kv_len:
            return None
    elif (depth, final, kv_len) not in TRIE_DECODE_STEPS or stats is None:
        return None
    prefixes = None
    if depth:
        prefixes = request_tensors(
            prefix_codes, beam_widths, device, torch.int64, tail=(depth,)
        )
        if prefixes is None:
            return None
    packed = projection.segment_args(
        beam_widths,
        first=depth == 0,
        limits=(2, MAX_BEAM_WIDTH),
        prefixes=prefixes,
        kv_len=kv_len,
        **inputs,
    )
    if packed is None:
        return None
    if depth == 0:
        return _try_select_prefill(metadata, packed, token_start, final)

    tiles_per_row = stats.shape[1]
    if (
        not 0 < tiles_per_row <= _MAX_TILES_PER_ROW
        or logits.size(0) * max(c, tiles_per_row) >= 2**31
    ):
        return None
    # Use a rectangular grid for small, uniform batches. A device table
    # also supports uneven CTA groups and more requests than resident CTAs.
    use_request_table = num_requests > MAX_INLINE_REQUESTS or (
        num_requests > 1 and min(beam_widths) != max(beam_widths)
    )
    spec = device, depth, metadata.csr is not None
    module = _trie_module(
        *spec, prepared_only=prepared_only, use_request_table=use_request_table
    )
    if not use_request_table and (module is None or module.capacity < num_requests):
        use_request_table = True
        module = _trie_module(
            *spec, prepared_only=prepared_only, use_request_table=True
        )
    if module is None:
        return None

    blocks = module.capacity
    cta_group_offsets = None
    if use_request_table:
        cta_group_offsets = _cta_group_offsets(beam_widths, blocks)
    else:
        # Surplus CTAs mostly wait at barriers unless a parent has many children.
        blocks //= num_requests
        if metadata.max_degree <= MAX_WINNERS:
            blocks = min(blocks, max(_MIN_DECODE_CTAS, beam_widths[0]))
    return _launch_trie(
        module,
        blocks,
        packed,
        metadata,
        token_start,
        final,
        cta_group_offsets,
        stats=stats,
        kv=inputs.get("req_to_token"),
    )
