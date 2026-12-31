# SPDX-License-Identifier: Apache-2.0
"""Host-side preparation and launch of batched trie beam selection."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from sglang.kernels.ops.gemm.beam.tiles import num_tiles
from sglang.kernels.ops.sampling.beam.common import (
    MAX_BEAM_WIDTH,
    MAX_DECODE_CODES,
    MAX_INLINE_BEAM_GROUPS,
    MAX_ROOT_CODES,
    MAX_WINNERS,
    RADIX_STATE_I32_COUNT,
    THREADS_PER_CTA,
    TRIE_DECODE_STEPS,
    BeamProjection,
    CuteTrieSelection,
    KernelVariants,
    beam_group_tensors,
    current_device,
    projection_pair,
    trie_workspace_size_u64,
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
def _trie_module(device, depth, sparse, use_beam_group_table):
    from sglang.kernels.ops.sampling.beam.mega.jit import trie_kernel

    return trie_kernel(device, depth, sparse, use_beam_group_table)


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


def _cta_group_offsets(widths: Sequence[int], cta_capacity: int) -> Sequence[int]:
    """Reserve one CTA per BeamGroup and split the rest by cumulative beam width."""
    assert 1 <= len(widths) <= cta_capacity
    total_beam_width = sum(widths)
    remaining_ctas = cta_capacity - len(widths)
    cta_offsets = [0]
    cumulative_width = 0
    for group_idx, beam_width in enumerate(widths, 1):
        cumulative_width += beam_width
        cta_offsets.append(
            group_idx + remaining_ctas * cumulative_width // total_beam_width
        )
    return cta_offsets


def _launch_trie(
    module,
    grid_x_ctas,
    segment,
    metadata,
    token_start,
    final,
    cta_group_offsets=None,
    *,
    tile_stats=None,
    req_to_token=None,
):
    """Allocate the output views and private scratch for one cooperative launch."""
    total_beam_width, num_beam_groups = segment.offsets[-1], len(segment.offsets) - 1
    depth, codebook_size = metadata.depth, metadata.codebook_size
    workspace_size_u64 = trie_workspace_size_u64(
        num_beam_groups,
        total_beam_width,
        codebook_size,
        metadata.max_degree,
        depth == 0,
    )
    try:
        out = segment.outputs(prefix_width=0 if final else depth + 1)
        # The int64 workspace is shared by the launch until stream completion.
        scratch = out.tokens.new_empty((workspace_size_u64,))
    except torch.cuda.OutOfMemoryError:
        return None

    mask_or_rank_bitmap = metadata.rank if depth else metadata.source
    launched = segment.launch(
        module,
        grid_x_ctas,
        tile_stats,
        metadata.ptr,
        metadata.children,
        mask_or_rank_bitmap,
        req_to_token,
        out.tokens,
        out.parent_idx,
        out.cum_logprobs,
        out.prefix_codes,
        out.old_kv,
        out.new_kv,
        scratch,
        codebook_size,
        metadata.max_degree,
        token_start,
        cta_group_offsets=cta_group_offsets,
    )
    return out if launched else None


def _try_select_prefill(metadata, segment, token_start, final):
    logits = segment.logits
    device = logits.device
    codebook_size = metadata.codebook_size
    num_beam_groups = len(segment.offsets) - 1
    rows, vocab_size = logits.shape
    if (
        not valid(metadata.source, device, torch.bool, (1, codebook_size))
        or not _MIN_ROOT_VOCAB <= vocab_size <= _MAX_ROOT_VOCAB
        or not 0 <= metadata.max_degree <= codebook_size
        or not valid(logits, device, torch.float32, (rows, vocab_size))
        or rows * vocab_size >= 2**31
        or vocab_size <= codebook_size
        or vocab_size < token_start + codebook_size
    ):
        return None
    module = _trie_module(
        device,
        0,
        False,
        use_beam_group_table=num_beam_groups > MAX_INLINE_BEAM_GROUPS,
        prepared_only=True,
    )
    # Cover every root winner even if the vocabulary reduction needs fewer CTAs.
    winners_per_cta = THREADS_PER_CTA // 8  # rank_root assigns eight lanes per winner.
    min_ctas = (
        min(codebook_size, MAX_WINNERS) + winners_per_cta - 1
    ) // winners_per_cta
    if module is None or min_ctas * num_beam_groups > module.capacity:
        return None
    # Keep the reference FP32 partitioning at eight logits per thread.
    logits_per_cta = 8 * THREADS_PER_CTA
    target_ctas = min(
        MAX_WINNERS // winners_per_cta,
        (vocab_size + logits_per_cta - 1) // logits_per_cta,
    )
    ctas_per_beam_group = max(
        min_ctas, min(target_ctas, module.capacity // num_beam_groups)
    )

    return _launch_trie(
        module, ctas_per_beam_group, segment, metadata, token_start, final
    )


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
    """Select W=2..2048 per BeamGroup on SM90/100/120. Serving requires W,C > 32.

    D0 takes contiguous FP32 [R,V] with 2048 <= V <= 2**21, 2 <= C <= 16384,
    V > C, token_start+C <= V and R*V < 2**31. Each group needs at least
    ceil(min(C,2048)/32) resident CTAs.

    D1/D2 take adjacent FP32 [R,C] views (2 <= C <= 8192) and packed int64
    tile stats [R,T] with 1 <= T <= 2**24 and R*max(C,T) < 2**31. R counts
    physical rows. D1 remaps one KV slot. D2 is final and accepts dense or CSR.
    D0 ranks by logit then code. D1/D2 rank by descending FP32 cumulative
    score, then ascending parent ID and candidate child code. Padding and
    masked logits use the first legal code (or zero) only at writeback.
    Device-table decode declines before launch if the grid cannot assign at
    least one CTA to each BeamGroup.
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

    tile_stats = None
    if depth == 0:
        if any(
            t is not None for t in (leader_tile_stats, tail_logits, tail_tile_stats)
        ):
            return None
    else:
        leader_stats = leader_tile_stats
        if (
            leader_stats is None
            or leader_stats.ndim != 2
            or leader_stats.size(0) != leader_logits.size(0)
        ):
            return None
        if leader_stats.dtype != torch.int64 or leader_stats.device != device:
            return None
        tile_stats = projection_pair(leader_stats, tail_tile_stats)
        if (
            tile_stats is None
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
        tile_stats=tile_stats,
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
    codebook_size, depth = metadata.codebook_size, metadata.depth
    num_beam_groups = len(beam_widths)
    # The launch views can address at most INT32_MAX int32 state elements.
    if num_beam_groups * RADIX_STATE_I32_COUNT >= 2**31:
        return None
    if (
        metadata.source.device != device
        or not 0 <= token_start <= 2**31 - 1 - codebook_size
    ):
        return None
    tile_stats = projection.tile_stats
    if depth == 0:
        if kv_len:
            return None
    elif (depth, final, kv_len) not in TRIE_DECODE_STEPS or tile_stats is None:
        return None
    prefixes = None
    if depth:
        prefixes = beam_group_tensors(
            prefix_codes, beam_widths, device, torch.int64, tail=(depth,)
        )
        if prefixes is None:
            return None
    segment = projection.segment_args(
        beam_widths,
        is_prefill=depth == 0,
        limits=(2, MAX_BEAM_WIDTH),
        prefixes=prefixes,
        kv_len=kv_len,
        **inputs,
    )
    if segment is None:
        return None
    if depth == 0:
        return _try_select_prefill(metadata, segment, token_start, final)

    tiles_per_row = tile_stats.shape[1]
    if (
        not 0 < tiles_per_row <= _MAX_TILES_PER_ROW
        or logits.size(0) * max(codebook_size, tiles_per_row) >= 2**31
    ):
        return None
    # Only small, uniform batches can use a rectangular decode grid.
    mixed_widths = num_beam_groups > 1 and min(beam_widths) != max(beam_widths)
    use_beam_group_table = num_beam_groups > MAX_INLINE_BEAM_GROUPS or mixed_widths
    spec = device, depth, metadata.csr is not None
    module = _trie_module(
        *spec, prepared_only=prepared_only, use_beam_group_table=use_beam_group_table
    )
    if not use_beam_group_table and (
        module is None or module.capacity < num_beam_groups
    ):
        use_beam_group_table = True
        module = _trie_module(
            *spec, prepared_only=prepared_only, use_beam_group_table=True
        )
    if module is None:
        return None

    grid_x_ctas = module.capacity
    cta_group_offsets = None
    if use_beam_group_table:
        # For small mixed batches, cap the grid before partitioning it. Extra
        # CTAs beyond the parent rows still participate in every group barrier.
        if (
            mixed_widths
            and metadata.max_degree <= MAX_WINNERS
            and segment.offsets[-1] < grid_x_ctas
        ):
            target_ctas = sum(max(_MIN_DECODE_CTAS, width) for width in beam_widths)
            grid_x_ctas = min(grid_x_ctas, target_ctas)
        # A flat grid needs at least one CTA per BeamGroup.
        if num_beam_groups > grid_x_ctas:
            return None
        cta_group_offsets = _cta_group_offsets(beam_widths, grid_x_ctas)
    else:
        # Surplus CTAs mostly wait at barriers unless a parent has many children.
        grid_x_ctas //= num_beam_groups
        if metadata.max_degree <= MAX_WINNERS:
            grid_x_ctas = min(grid_x_ctas, max(_MIN_DECODE_CTAS, beam_widths[0]))
    return _launch_trie(
        module,
        grid_x_ctas,
        segment,
        metadata,
        token_start,
        final,
        cta_group_offsets,
        tile_stats=tile_stats,
        req_to_token=inputs.get("req_to_token"),
    )
