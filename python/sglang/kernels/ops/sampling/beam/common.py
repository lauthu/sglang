# SPDX-License-Identifier: Apache-2.0
"""Shared beam output types, launch eligibility and argument packing."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import msgspec
import torch

from sglang.kernels.arch import current_arch

# Maximum records passed by value. Device tables can hold more requests.
INLINE_GROUPS = 8
BLOCK = 256
WARPS_PER_CTA = BLOCK // 32


class CuteTrieSelection(msgspec.Struct):
    """Batched trie selection outputs across groups."""

    tokens: torch.Tensor
    parent_idx: torch.Tensor
    cum_logprobs: torch.Tensor
    prefix_codes: torch.Tensor | None
    old_kv: torch.Tensor | None
    new_kv: torch.Tensor | None
    offsets: list[int]
    row_offsets: list[int]


class CuteVocabSelection(msgspec.Struct):
    """Batched unconstrained vocabulary beam selection outputs across groups."""

    tokens: torch.Tensor
    parent_idx: torch.Tensor
    cum_logprobs: torch.Tensor
    num_survivors: torch.Tensor | None
    fin_tokens: torch.Tensor | None
    fin_parent_idx: torch.Tensor | None
    fin_cum_logprobs: torch.Tensor | None
    num_finished: torch.Tensor | None
    old_kv: torch.Tensor | None
    new_kv: torch.Tensor | None
    offsets: list[int]
    cand_2w_offsets: list[int]
    row_offsets: list[int]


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


def group_tensors(value, widths, device, dtype, tail=()):
    """Validate one view per group without packing disjoint CUDA allocations."""
    if isinstance(value, torch.Tensor):
        if not valid(value, device, dtype, (sum(widths), *tail)):
            return None
        return value.split(widths) if len(widths) > 1 else (value,)
    if value is None or len(value) != len(widths):
        return None
    value = tuple(value)
    for t, w in zip(value, widths, strict=True):
        if not valid(t, device, dtype, (w, *tail)):
            return None
    return value


def kv_remap_rows(table, rows, starts, length, widths, device):
    """Check the live KV spans before either selector can write to the table."""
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
    return group_tensors(rows, widths, device, torch.int64)


def upload_records(params, layout, device):
    """Copy records on the launch stream.

    Allocate inside capture so PyTorch's graph-private pinned pool owns the
    memcpy source. An eager staging tensor could be overwritten before replay.
    """
    try:
        host = torch.tensor(
            params[layout.HEADER :], dtype=torch.int64, device="cpu", pin_memory=True
        )
    except torch.AcceleratorError as exc:
        # cudaHostAlloc reports cudaErrorMemoryAllocation through the runtime.
        # Smaller inline launches need no pinned buffer.
        if getattr(exc, "error_code", None) != 2:
            raise
        raise torch.cuda.OutOfMemoryError(str(exc)) from exc
    return host.to(device, non_blocking=True)


class BeamSegment(msgspec.Struct, frozen=True):
    """Validated launch arguments for a subset of the physical projection.

    The ABI stores raw addresses. Retain the views, even for lazy sequences
    that create new CUDA tensors on each access, until the launch returns.
    """

    logits: torch.Tensor
    layout: type
    params: list[int]
    offsets: list[int]
    row_offsets: list[int]
    priors: tuple[torch.Tensor, ...]
    kv_rows: tuple[torch.Tensor, ...] | None
    kv_len: int

    def outputs(self, *, prefix_width=None, stops=False):
        """Reserve output and KV spans before launch. Only vocabulary EOS needs 2W extra slots."""
        params, layout = self.params, self.layout
        offsets, rows = self.offsets, self.row_offsets
        w, groups = offsets[-1], len(offsets) - 1
        n = 3 * w if stops else w
        old = new = None
        if self.kv_len:
            old = self.logits.new_empty((w, self.kv_len), dtype=torch.int32)
            new = torch.empty_like(old)
            params[layout.OLD_KV] = old.data_ptr()
            params[layout.NEW_KV] = new.data_ptr()
        # Only EOS needs views into larger output buffers.
        tokens = self.logits.new_empty((n,), dtype=torch.int64)
        parents = torch.empty_like(tokens)
        scores = self.logits.new_empty((n,), dtype=torch.float32)
        params[layout.TOKENS] = tokens.data_ptr()
        params[layout.PARENTS] = parents.data_ptr()
        params[layout.SCORES] = scores.data_ptr()
        if prefix_width is not None:
            prefix = tokens.new_empty((w, prefix_width)) if prefix_width else None
            if prefix is not None:
                params[layout.OUT_PREFIX] = prefix.data_ptr()
            return CuteTrieSelection(
                tokens, parents, scores, prefix, old, new, offsets, rows
            )

        counts = tokens.new_empty((2 * groups,)) if stops else None
        params[layout.COUNTS] = counts.data_ptr() if stops else 0
        return CuteVocabSelection(
            tokens=tokens[:w] if stops else tokens,
            parent_idx=parents[:w] if stops else parents,
            cum_logprobs=scores[:w] if stops else scores,
            num_survivors=counts[:groups] if stops else None,
            fin_tokens=tokens[w:] if stops else None,
            fin_parent_idx=parents[w:] if stops else None,
            fin_cum_logprobs=scores[w:] if stops else None,
            num_finished=counts[groups:] if stops else None,
            old_kv=old,
            new_kv=new,
            offsets=offsets,
            cand_2w_offsets=[2 * o for o in offsets],
            row_offsets=rows,
        )

    def launch(self, module, grid, upload, teams=None):
        """Upload indirect descriptors before launch. Never retry after KV writes."""
        params, layout = self.params, self.layout
        groups = len(self.offsets) - 1
        if teams is not None or groups > INLINE_GROUPS:
            if teams is not None:
                params.extend(teams)
            try:
                records = upload(params, layout, self.logits.device)
            except torch.cuda.OutOfMemoryError:
                return False
            params = params[: layout.HEADER] + [records.data_ptr()]
            if teams is not None:
                params.append(groups)
        module.launch(params, grid)
        return True


class BeamProjection(msgspec.Struct, frozen=True):
    """Borrow the complete projection once. Segments keep physical row indices."""

    logits: torch.Tensor
    leaders: int
    tile_stats: torch.Tensor | None = None

    def segment_args(
        self,
        layout,
        widths: Sequence[int],
        *,
        leader_rows: Sequence[int],
        cum_logprobs: torch.Tensor | Sequence[torch.Tensor],
        tail_starts: Sequence[int] | None = None,
        req_to_token: torch.Tensor | None = None,
        kv_rows: torch.Tensor | Sequence[torch.Tensor] | None = None,
        kv_starts: Sequence[int] | None = None,
        kv_len: int = 0,
        first: bool,
        limits: tuple[int, int],
        dynamic: bool = False,
        native: bool = False,
    ) -> BeamSegment | None:
        """Preserve physical inputs and pack group-local output offsets."""
        groups, device = len(widths), self.logits.device
        if not 1 <= groups <= self.leaders or len(leader_rows) != groups:
            return None
        if not dynamic and groups > INLINE_GROUPS:
            return None
        low, high = limits
        if min(widths) < low or max(widths) > high:
            return None
        if not first:
            rows = self.logits.size(0)
            if tail_starts is None or len(tail_starts) != groups:
                return None
            if not sum(widths) <= rows < 2**31:
                return None
        elif not native and tail_starts is not None:
            return None
        priors = group_tensors(
            cum_logprobs, [1] * groups if first else widths, device, torch.float32
        )
        if priors is None:
            return None

        params = [0] * (
            layout.HEADER + groups * layout.STRIDE if dynamic else layout.COUNT
        )
        params[layout.LOGITS] = self.logits.data_ptr()
        indices = None
        if kv_len:
            indices = kv_remap_rows(
                req_to_token, kv_rows, kv_starts, kv_len, widths, device
            )
            if indices is None:
                return None
            params[layout.KV_PITCH] = req_to_token.shape[1]
            table = req_to_token.data_ptr()
            if native:
                params[layout.KV_LEN] = kv_len
            else:
                params[layout.REQ_TO_TOKEN] = table
        elif not native and any(
            t is not None for t in (req_to_token, kv_rows, kv_starts)
        ):
            return None

        offsets = [0]
        for i, width in enumerate(widths):
            if not 0 <= leader_rows[i] < self.leaders:
                return None
            base = i * layout.STRIDE
            if not first:
                if not 0 <= tail_starts[i] <= rows - self.leaders - (width - 1):
                    return None
                params[base + layout.TAIL] = self.leaders + tail_starts[i]
            if indices is not None:
                params[base + layout.KV_ROWS] = indices[i].data_ptr()
                if native:
                    params[base + layout.TABLE] = table + 4 * kv_starts[i]
                else:
                    params[base + layout.KV_START] = kv_starts[i]
            params[base + layout.WIDTH] = width
            params[base + layout.LEADER] = leader_rows[i]
            params[base + layout.PRIOR] = priors[i].data_ptr()
            params[base + layout.OFFSET] = offsets[-1]
            offsets.append(offsets[-1] + width)
        row_offsets = list(range(groups + 1)) if first else offsets
        return BeamSegment(
            self.logits, layout, params, offsets, row_offsets, priors, indices, kv_len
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
        allow_padded=False,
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
        logits = projection_pair(leader, tail, allow_padded=allow_padded)
        return cls(logits, leader.size(0), tile_stats) if logits is not None else None


def projection_pair(leader, tail, *, allow_padded=False) -> torch.Tensor | None:
    """Rejoin adjacent views. Only native logits can have a padded row pitch."""
    rows, n = leader.shape
    pitch = leader.stride(0)
    if (
        not isinstance(tail, torch.Tensor)
        or tail.ndim != 2
        or tail.shape[1] != n
        or tail.device != leader.device
        or tail.dtype != leader.dtype
        or pitch < n
        or (pitch != n and not allow_padded)
        or leader.stride() != (pitch, 1)
        or tail.stride() != (pitch, 1)
        or leader.untyped_storage().data_ptr() != tail.untyped_storage().data_ptr()
        or tail.storage_offset() != leader.storage_offset() + rows * pitch
    ):
        return None
    return leader.as_strided((rows + tail.size(0), n), (pitch, 1))


class KernelVariants:
    """Cache inline and table kernels independently. Never JIT on a cold capture."""

    def __init__(self, layout, build, *, min_blocks=(0, 0), table_words=1):
        self.layout, self.build = layout, build
        self.min_blocks, self.table_words = min_blocks, table_words
        self.modules = {}

    def __call__(self, device, *spec, indirect=False, prepared_only=False):
        key = device, *spec, indirect
        if key not in self.modules:
            if prepared_only or torch.cuda.is_current_stream_capturing():
                return None

            from sglang.kernels.ops.sampling.beam.launch import compile_beam

            count = (
                self.layout.HEADER + self.table_words if indirect else self.layout.COUNT
            )
            try:
                self.modules[key] = compile_beam(
                    self.build(device, *spec),
                    count,
                    device,
                    min_blocks_per_mp=self.min_blocks[indirect],
                )
            except (ImportError, OSError, RuntimeError):
                logging.getLogger(__name__).warning(
                    "Cannot prepare %s", self.layout.__name__, exc_info=True
                )
                self.modules[key] = None
        return self.modules[key]

    def prepare(self, device, *spec, allow_table_only=False):
        if device is None or torch.cuda.is_current_stream_capturing():
            return False
        inline = self(device, *spec)
        table = self(device, *spec, indirect=True)
        return (inline is not None and inline.capacity > 0) or (
            allow_table_only and table is not None and table.capacity > 0
        )
