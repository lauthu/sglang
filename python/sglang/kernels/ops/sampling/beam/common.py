# SPDX-License-Identifier: Apache-2.0
"""Shared beam output types, launch eligibility and per-group descriptors."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import msgspec
import torch

from sglang.kernels.arch import current_arch

# Match params.cuh and workspace.cuh. Each state has two counters, one histogram per
# radix pass, one padding element and a barrier counter, all in int32 elements.
MAX_INLINE_BEAM_GROUPS = 8
THREADS_PER_CTA = 256
RADIX_PASSES_PER_64_BITS = 6
RADIX_BINS = 1 << 11
MAX_WINNERS = RADIX_BINS
RADIX_STATE_I32_COUNT = 2 + RADIX_PASSES_PER_64_BITS * RADIX_BINS + 2
RADIX_STATE_U64_COUNT = RADIX_STATE_I32_COUNT // 2

# Serving preserves CUDA topk tie order for small widths. Direct trie
# callers can still select widths down to two.
SMALL_TOPK_LIMIT = 32
MAX_BEAM_WIDTH = MAX_WINNERS
MAX_ROOT_CODES = 16384
MAX_DECODE_CODES = 8192
TRIE_DECODE_STEPS = ((1, False, 1), (2, True, 0))  # depth, final, KV length


# Mirror workspace.cuh in 64-bit elements. test_jit_workspace_layout checks
# every C++ region against these allocations without a serving-time FFI call.
def trie_workspace_size_u64(
    num_beam_groups, total_beam_width, codebook_size, max_degree, is_prefill
):
    """TrieWorkspaceLayout.workspace_size_u64 for one field-major launch."""
    winner_slots = num_beam_groups * MAX_WINNERS
    state_and_winners_u64 = num_beam_groups * RADIX_STATE_U64_COUNT + winner_slots
    if is_prefill:
        # One key per code and a pair of FP32 partials per possible CTA.
        return state_and_winners_u64 + num_beam_groups * (
            codebook_size + THREADS_PER_CTA
        )
    # Padding on the first ceil(beam_width / codebook_size) parents costs
    # less than two extra slots per beam on average. Writes are compact.
    candidate_slots_per_beam = min(codebook_size, max_degree + 2)
    candidate_capacity = total_beam_width * candidate_slots_per_beam
    # Round once after both uint32 arrays, even for odd candidate_capacity.
    logit_keys_size_u64 = (candidate_capacity + winner_slots + 1) // 2
    return state_and_winners_u64 + candidate_capacity + logit_keys_size_u64


class CuteTrieSelection(msgspec.Struct):
    """Ordered winners from G BeamGroups, packed by output offset."""

    tokens: torch.Tensor  # [total_beam_width] vocabulary IDs
    parent_idx: torch.Tensor  # [total_beam_width] group-local parent IDs
    cum_logprobs: torch.Tensor  # [total_beam_width] FP32 scores
    prefix_codes: torch.Tensor | None  # [total_beam_width, depth + 1] unless final
    old_kv: torch.Tensor | None  # [total_beam_width, 1] D1 snapshot
    new_kv: torch.Tensor | None  # [total_beam_width, 1] D1 remap
    offsets: list[int]  # [G + 1] output boundaries in beams
    row_offsets: list[int]  # [G + 1] logical input boundaries in BeamRows


def supported_arch() -> bool:
    cuda = current_arch().cuda
    return cuda is not None and cuda.capability in ((9, 0), (10, 0), (12, 0))


def current_device(device: torch.device) -> torch.device | None:
    """Resolve an unindexed CUDA device before caching per-device launch handles."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    current = torch.cuda.current_device()
    if device.index not in (None, current) or not supported_arch():
        return None
    return torch.device("cuda", current)


def valid(tensor, device, dtype, shape) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.shape == shape
        and tensor.is_contiguous()
    )


class BeamGroupTensors(msgspec.Struct, frozen=True):
    """Device byte addresses[num_beam_groups] and owners of the borrowed views.

    Entry i points to contiguous [widths[i], *tail] in either its own tensor
    or a slice of [sum(widths), *tail]. Prefill priors use widths[i] = 1.
    """

    owners: tuple[torch.Tensor, ...]
    addresses: list[int]


def beam_group_tensors(value, widths, device, dtype, tail=()):
    """Borrow a packed tensor directly or one contiguous view per BeamGroup."""
    if isinstance(value, torch.Tensor):
        if not valid(value, device, dtype, (sum(widths), *tail)):
            return None
        address = value.data_ptr()
        addresses = [address]
        if len(widths) > 1:
            row_stride_bytes = value.stride(0) * value.element_size()
            for width in widths[:-1]:
                address += width * row_stride_bytes
                addresses.append(address)
        return BeamGroupTensors((value,), addresses)
    if value is None or len(value) != len(widths):
        return None
    value = tuple(value)
    for t, w in zip(value, widths, strict=True):
        if not valid(t, device, dtype, (w, *tail)):
            return None
    return BeamGroupTensors(value, [t.data_ptr() for t in value])


def kv_remap_rows(table, rows, starts, length, widths, device):
    """Validate int32 table[num_req_slots, kv_pitch] and spans of length KV slots.

    Each group selects rows[width] and columns [start, start + length).
    """
    if (
        starts is None
        or len(starts) != len(widths)
        or not isinstance(table, torch.Tensor)
        or table.ndim != 2
        or table.shape[0] < sum(widths)
        or not valid(table, device, torch.int32, table.shape)
        or any(
            not 0 <= start <= min(table.shape[1], 2**31) - length for start in starts
        )
    ):
        return None
    return beam_group_tensors(rows, widths, device, torch.int64)


def upload_records(params, device):
    """Copy records on the launch stream.

    Allocate inside capture so PyTorch's graph-private pinned pool owns the
    memcpy source. An eager staging tensor could be overwritten before replay.
    """
    try:
        host = torch.tensor(params, dtype=torch.int64, device="cpu", pin_memory=True)
    except torch.AcceleratorError as exc:
        # cudaHostAlloc reports cudaErrorMemoryAllocation through the runtime.
        # Smaller inline launches need no pinned buffer.
        if getattr(exc, "error_code", None) != 2:
            raise
        raise torch.cuda.OutOfMemoryError(str(exc)) from exc
    return host.to(device, non_blocking=True)


class BeamSegment(msgspec.Struct, frozen=True):
    """Validated launch arguments for a subset of the physical projection.

    For G BeamGroups, offsets and row_offsets are [G + 1] prefix sums in
    output beams and logical input BeamRows. One BeamGroup consumes one
    root row at D0 or beam_width parent rows at D1/D2.

    The ABI stores raw addresses. Retain the views, even for lazy sequences
    that create new CUDA tensors on each access, until the launch returns.
    """

    logits: torch.Tensor  # [R, V] at D0 or [R, C] on decode
    records: list[int]  # [G * 4] at D0 or [G * 8] at D1/D2, before any CTA boundaries
    offsets: list[int]  # [G + 1] output boundaries in beams
    row_offsets: list[int]  # [G + 1] logical input boundaries in BeamRows
    priors: BeamGroupTensors
    prefixes: BeamGroupTensors | None
    kv_rows: BeamGroupTensors | None
    kv_len: int

    def outputs(self, *, prefix_width):
        """Reserve output and KV spans before launch."""
        offsets, row_offsets = self.offsets, self.row_offsets
        total_beam_width = offsets[-1]
        old_kv = new_kv = None
        if self.kv_len:
            old_kv = self.logits.new_empty(
                (total_beam_width, self.kv_len), dtype=torch.int32
            )
            new_kv = torch.empty_like(old_kv)
        tokens = self.logits.new_empty((total_beam_width,), dtype=torch.int64)
        parents = torch.empty_like(tokens)
        scores = self.logits.new_empty((total_beam_width,), dtype=torch.float32)
        prefix = (
            tokens.new_empty((total_beam_width, prefix_width)) if prefix_width else None
        )
        return CuteTrieSelection(
            tokens, parents, scores, prefix, old_kv, new_kv, offsets, row_offsets
        )

    def launch(self, module, blocks, *args, cta_group_offsets=None):
        """Pass up to MAX_INLINE_BEAM_GROUPS records by value or upload a device table.

        Only Trie decode can append CTA group offsets, which always require a
        table even for a small batch. Only allocation and upload can decline.
        """
        num_beam_groups = len(self.offsets) - 1
        beam_group_records, beam_group_table = self.records, None
        if cta_group_offsets is not None or num_beam_groups > MAX_INLINE_BEAM_GROUPS:
            if cta_group_offsets is not None:
                beam_group_records = [*self.records, *cta_group_offsets]
            try:
                beam_group_table = upload_records(
                    beam_group_records, self.logits.device
                )
            except torch.cuda.OutOfMemoryError:
                return False
            beam_group_records = []
        # A failed launch may already have modified KV. Propagate every error.
        module.launch(
            self.logits,
            *args,
            num_beam_groups,
            blocks,
            beam_group_records,
            beam_group_table,
        )
        return True


class BeamProjection(msgspec.Struct, frozen=True):
    """Borrow R physical rows shared by segments with N logical BeamRows each."""

    logits: torch.Tensor  # [R, V] at D0 or [R, C] on decode
    leaders: int
    tile_stats: torch.Tensor | None = None  # [R, tiles_per_row] packed int64 on decode

    def segment_args(
        self,
        widths: Sequence[int],
        *,
        leader_rows: Sequence[int],
        cum_logprobs: torch.Tensor | Sequence[torch.Tensor],
        tail_starts: Sequence[int] | None = None,
        req_to_token: torch.Tensor | None = None,
        kv_rows: torch.Tensor | Sequence[torch.Tensor] | None = None,
        kv_starts: Sequence[int] | None = None,
        kv_len: int = 0,
        is_prefill: bool,
        limits: tuple[int, int],
        prefixes: BeamGroupTensors | None = None,
    ) -> BeamSegment | None:
        """Preserve physical inputs and pack group-local output offsets."""
        num_beam_groups, device = len(widths), self.logits.device
        if (
            not 1 <= num_beam_groups <= self.leaders
            or len(leader_rows) != num_beam_groups
        ):
            return None
        low, high = limits
        if min(widths) < low or max(widths) > high:
            return None
        if not is_prefill:
            rows = self.logits.size(0)
            if tail_starts is None or len(tail_starts) != num_beam_groups:
                return None
            if not sum(widths) <= rows < 2**31:
                return None
        elif tail_starts is not None:
            return None
        parent_scores = beam_group_tensors(
            cum_logprobs,
            [1] * num_beam_groups if is_prefill else widths,
            device,
            torch.float32,
        )
        if parent_scores is None:
            return None

        beam_group_records = []
        kv_views = None
        if kv_len:
            kv_views = kv_remap_rows(
                req_to_token, kv_rows, kv_starts, kv_len, widths, device
            )
            if kv_views is None:
                return None
        elif any(t is not None for t in (req_to_token, kv_rows, kv_starts)):
            return None

        offsets = [0]
        for i, beam_width in enumerate(widths):
            if not 0 <= leader_rows[i] < self.leaders:
                return None
            tail_start_row = self.leaders
            if not is_prefill:
                if not 0 <= tail_starts[i] <= rows - self.leaders - (beam_width - 1):
                    return None
                tail_start_row += tail_starts[i]
            kv_rows_ptr = kv_views.addresses[i] if kv_views else 0  # D1 only
            parent_scores_ptr = parent_scores.addresses[i]  # float32[1 or beam_width]
            leader_row = leader_rows[i]
            # Emit each group once, in the field order of beam/params.cuh.
            if is_prefill:
                beam_group_records.extend(
                    (parent_scores_ptr, leader_row, beam_width, offsets[-1])
                )
            else:
                kv_start = kv_starts[i] if kv_views else 0
                prefix_codes_ptr = prefixes.addresses[i]  # int64[beam_width, depth]
                beam_group_records.extend(
                    (
                        prefix_codes_ptr,
                        parent_scores_ptr,
                        kv_rows_ptr,
                        beam_width,
                        leader_row,
                        tail_start_row,
                        kv_start,
                        offsets[-1],
                    )
                )
            offsets.append(offsets[-1] + beam_width)
        row_offsets = list(range(num_beam_groups + 1)) if is_prefill else offsets
        return BeamSegment(
            self.logits,
            beam_group_records,
            offsets,
            row_offsets,
            parent_scores,
            prefixes,
            kv_views,
            kv_len,
        )

    @classmethod
    def from_views(
        cls,
        leader,
        tail=None,
        columns=None,
        dtype=None,
        *,
        first=False,
        tile_stats=None,
    ):
        """Check the physical layout once, before splitting the launch into segments."""
        if (
            not leader.is_cuda
            or leader.device.index != torch.cuda.current_device()
            or leader.ndim != 2
            or (columns is not None and leader.size(1) != columns)
            or (dtype is not None and leader.dtype != dtype)
        ):
            return None
        if first:
            return cls(leader, leader.size(0)) if leader.is_contiguous() else None
        logits = projection_pair(leader, tail)
        return cls(logits, leader.size(0), tile_stats) if logits is not None else None


def projection_pair(leader, tail) -> torch.Tensor | None:
    """Rejoin adjacent views of a contiguous row-major tensor."""
    rows, n = leader.shape
    pitch = leader.stride(0)
    if (
        not isinstance(tail, torch.Tensor)
        or tail.ndim != 2
        or tail.shape[1] != n
        or tail.device != leader.device
        or tail.dtype != leader.dtype
        or pitch != n
        or leader.stride() != (pitch, 1)
        or tail.stride() != (pitch, 1)
        or leader.untyped_storage().data_ptr() != tail.untyped_storage().data_ptr()
        or tail.storage_offset() != leader.storage_offset() + rows * pitch
    ):
        return None
    return leader.as_strided((rows + tail.size(0), n), (pitch, 1))


class KernelVariants:
    """Cache a launch handle or None per device, spec and group storage mode."""

    def __init__(self, build):
        self.build = build
        self.modules = {}

    def __call__(self, device, *spec, use_beam_group_table=False, prepared_only=False):
        cache_key = device, *spec, use_beam_group_table
        if prepared_only or cache_key in self.modules:
            return self.modules.get(cache_key)
        if torch.cuda.is_current_stream_capturing():
            return None

        try:
            self.modules[cache_key] = self.build(device, *spec, use_beam_group_table)
        except (ImportError, OSError, RuntimeError):
            logging.getLogger(__name__).warning(
                "Cannot prepare %s for %s",
                self.build.__name__,
                cache_key,
                exc_info=True,
            )
            self.modules[cache_key] = None
        return self.modules[cache_key]

    def prepare(self, device, *spec, allow_table_only=False):
        if device is None or torch.cuda.is_current_stream_capturing():
            return False
        inline = self(device, *spec)
        table = self(device, *spec, use_beam_group_table=True)
        return inline is not None or (allow_table_only and table is not None)
