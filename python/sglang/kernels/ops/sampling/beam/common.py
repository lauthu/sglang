# SPDX-License-Identifier: Apache-2.0
"""Shared beam output types, launch eligibility and per-request descriptors."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.beam.tiles import LM_HEAD_TILE_N, num_tiles

# Match params.cuh and workspace.cuh. Each state has two counters, one histogram per
# radix pass, a queue slot and a barrier counter, all in int32 elements.
MAX_INLINE_REQUESTS = 8
THREADS_PER_CTA = 256
RADIX_PASSES_PER_KEY = 6
RADIX_BINS = 1 << 11
MAX_WINNERS = RADIX_BINS
RADIX_STATE_INTS = 2 + RADIX_PASSES_PER_KEY * RADIX_BINS + 2
RADIX_STATE_WORDS = RADIX_STATE_INTS // 2

# Serving preserves CUDA topk tie order for small widths. Direct prefill
# and trie callers can still select widths down to two.
SMALL_TOPK_LIMIT = 32
MAX_BEAM_WIDTH = MAX_WINNERS
MAX_ROOT_CODES = 16384
MAX_DECODE_CODES = 8192
MAX_KV_REMAP_LEN = 256
TRIE_DECODE_STEPS = ((1, False, 1), (2, True, 0))  # depth, final, KV length

# Match the FP32 reduction tree and vector loads in native_row_norm.cuh.
NATIVE_STEP = 64 * THREADS_PER_CTA
VECTOR_BYTES = 16


def native_steps(vocab: int) -> int:
    return (vocab + NATIVE_STEP - 1) // NATIVE_STEP


# Mirror workspace.cuh in 64-bit words. test_jit_workspace_layout checks
# every C++ region against these allocations without a serving-time FFI call.
def trie_workspace_words(num_requests, total_width, codes, max_degree, first):
    """TrieWorkspaceLayout.total_words for one field-major launch."""
    winner_slots = num_requests * MAX_WINNERS
    state_and_winners = num_requests * RADIX_STATE_WORDS + winner_slots
    if first:
        # One key per code and a pair of FP32 partials per possible CTA.
        return state_and_winners + num_requests * (codes + THREADS_PER_CTA)
    key_stride = min(codes, max_degree + 2)
    candidate_slots = total_width * key_stride
    # raw_winners follows raw immediately, including at odd uint32 indices.
    raw_words = (candidate_slots + winner_slots + 1) // 2
    return state_and_winners + candidate_slots + raw_words


def vocab_workspace_words(tiles, steps, parents, target):
    """VocabWorkspaceLayout.total_words for one request. Only prefill has steps."""
    tile_count = parents * tiles
    tile_target = min(tile_count, target)
    candidate_slots = max(tile_count, LM_HEAD_TILE_N * tile_target)
    keys_and_winners = candidate_slots + MAX_WINNERS
    # One float2 per task and independent tile and token radix states.
    tasks = steps or parents
    raw_words = 0 if steps else (keys_and_winners + 1) // 2
    return keys_and_winners + tasks + 2 * RADIX_STATE_WORDS + raw_words


class CuteTrieSelection(msgspec.Struct):
    """Batched trie selection outputs across requests."""

    tokens: torch.Tensor
    parent_idx: torch.Tensor
    cum_logprobs: torch.Tensor
    prefix_codes: torch.Tensor | None
    old_kv: torch.Tensor | None
    new_kv: torch.Tensor | None
    offsets: list[int]
    row_offsets: list[int]


class CuteVocabSelection(msgspec.Struct):
    """Batched unconstrained vocabulary beam selection outputs across requests."""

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


class RequestTensors(msgspec.Struct, frozen=True):
    """Device byte addresses[num_requests] and owners of the borrowed views.

    Entry i points to contiguous [widths[i], *tail] in either its own tensor
    or a slice of [sum(widths), *tail]. Prefill priors use widths[i] = 1.
    """

    owners: tuple[torch.Tensor, ...]
    addresses: list[int]


def request_tensors(value, widths, device, dtype, tail=()):
    """Keep a packed tensor intact instead of creating one view per request."""
    if isinstance(value, torch.Tensor):
        if not valid(value, device, dtype, (sum(widths), *tail)):
            return None
        ptr = value.data_ptr()
        addresses = [ptr]
        if len(widths) > 1:
            stride = value.stride(0) * value.element_size()
            for width in widths[:-1]:
                ptr += width * stride
                addresses.append(ptr)
        return RequestTensors((value,), addresses)
    if value is None or len(value) != len(widths):
        return None
    value = tuple(value)
    for t, w in zip(value, widths, strict=True):
        if not valid(t, device, dtype, (w, *tail)):
            return None
    return RequestTensors(value, [t.data_ptr() for t in value])


def kv_remap_rows(table, rows, starts, length, widths, device):
    """Validate int32 table[num_req_slots, kv_pitch] and spans of length KV slots.

    Each request selects rows[width] and columns [start, start + length).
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
    return request_tensors(rows, widths, device, torch.int64)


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

    offsets and row_offsets are [num_requests + 1] prefix sums in output
    beams and logical input rows, respectively. vocab_words sums all request
    slices in 64-bit words and is zero for Trie.

    The ABI stores raw addresses. Retain the views, even for lazy sequences
    that create new CUDA tensors on each access, until the launch returns.
    """

    logits: torch.Tensor
    records: list[int]
    offsets: list[int]
    row_offsets: list[int]
    priors: RequestTensors
    kv_rows: RequestTensors | None
    kv_len: int
    vocab_words: int
    has_stops: bool

    def outputs(self, *, prefix_width=None, stops=False):
        """Reserve output and KV spans before launch. Only vocabulary EOS needs 2W extra slots."""
        offsets, rows = self.offsets, self.row_offsets
        w, num_requests = offsets[-1], len(offsets) - 1
        n = 3 * w if stops else w
        old = new = None
        if self.kv_len:
            old = self.logits.new_empty((w, self.kv_len), dtype=torch.int32)
            new = torch.empty_like(old)
        # Only EOS needs views into larger output buffers.
        tokens = self.logits.new_empty((n,), dtype=torch.int64)
        parents = torch.empty_like(tokens)
        scores = self.logits.new_empty((n,), dtype=torch.float32)
        if prefix_width is not None:
            prefix = tokens.new_empty((w, prefix_width)) if prefix_width else None
            return CuteTrieSelection(
                tokens, parents, scores, prefix, old, new, offsets, rows
            )

        counts = tokens.new_empty((2 * num_requests,)) if stops else None
        return CuteVocabSelection(
            tokens=tokens[:w] if stops else tokens,
            parent_idx=parents[:w] if stops else parents,
            cum_logprobs=scores[:w] if stops else scores,
            num_survivors=counts[:num_requests] if stops else None,
            fin_tokens=tokens[w:] if stops else None,
            fin_parent_idx=parents[w:] if stops else None,
            fin_cum_logprobs=scores[w:] if stops else None,
            num_finished=counts[num_requests:] if stops else None,
            old_kv=old,
            new_kv=new,
            offsets=offsets,
            cand_2w_offsets=[2 * o for o in offsets],
            row_offsets=rows,
        )

    def launch(self, module, blocks, *args, cta_group_offsets=None):
        """Pass up to MAX_INLINE_REQUESTS records by value or upload a device table.

        Only Trie decode can append CTA group offsets, which always require a
        table even for a small batch. Only allocation and upload can decline.
        """
        num_requests = len(self.offsets) - 1
        records, request_table = self.records, None
        if cta_group_offsets is not None or num_requests > MAX_INLINE_REQUESTS:
            if cta_group_offsets is not None:
                records.extend(cta_group_offsets)
            try:
                request_table = upload_records(records, self.logits.device)
            except torch.cuda.OutOfMemoryError:
                return False
            records = []
        # A failed launch may already have modified KV. Propagate every error.
        module.launch(self.logits, *args, num_requests, blocks, records, request_table)
        return True


class BeamProjection(msgspec.Struct, frozen=True):
    """Borrow logits[num_rows, vocab_size] with physical row IDs across segments.

    Only native vocab decode permits row padding (stride in logits elements).
    Trie decode also borrows int64 tile_stats[num_rows, tiles_per_row].
    """

    logits: torch.Tensor
    leaders: int
    tile_stats: torch.Tensor | None = None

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
        first: bool,
        limits: tuple[int, int],
        native: bool = False,
        prefixes: RequestTensors | None = None,
        stop_token_ids: tuple[torch.Tensor, ...] | None = None,
    ) -> BeamSegment | None:
        """Preserve physical inputs and pack request-local output offsets."""
        num_requests, device = len(widths), self.logits.device
        if not 1 <= num_requests <= self.leaders or len(leader_rows) != num_requests:
            return None
        low, high = limits
        if min(widths) < low or max(widths) > high:
            return None
        if not first:
            rows = self.logits.size(0)
            if tail_starts is None or len(tail_starts) != num_requests:
                return None
            if not sum(widths) <= rows < 2**31:
                return None
        elif not native and tail_starts is not None:
            return None
        priors = request_tensors(
            cum_logprobs, [1] * num_requests if first else widths, device, torch.float32
        )
        if priors is None:
            return None

        records = []
        indices = None
        if kv_len:
            indices = kv_remap_rows(
                req_to_token, kv_rows, kv_starts, kv_len, widths, device
            )
            if indices is None:
                return None
            table = req_to_token.data_ptr()  # int32[num_req_slots, kv_pitch]
            slot_bytes = req_to_token.element_size()
        elif not native and any(
            t is not None for t in (req_to_token, kv_rows, kv_starts)
        ):
            return None

        workspace = 0
        has_stops = False
        if native:
            vocab = self.logits.shape[1]
            tiles = num_tiles(vocab)
            steps = native_steps(vocab) if first else 0
        offsets = [0]
        for i, width in enumerate(widths):
            if not 0 <= leader_rows[i] < self.leaders:
                return None
            tail = self.leaders
            if not first:
                if not 0 <= tail_starts[i] <= rows - self.leaders - (width - 1):
                    return None
                tail += tail_starts[i]
            rows_ptr = indices.addresses[i] if indices else 0  # int64[width] or null
            prior = priors.addresses[i]  # float32[1 if first else width]
            leader = leader_rows[i]
            # Emit each request once, in the field order of beam/params.cuh.
            if native:
                stop_count = stops = 0
                if stop_token_ids is not None:
                    ids = stop_token_ids[i]
                    if not isinstance(ids, torch.Tensor) or ids.numel() >= 2**31:
                        return None
                    stop_count = ids.numel()
                    if stop_count:
                        if not valid(ids, device, torch.int64, (stop_count,)):
                            return None
                        stops = ids.data_ptr()  # int64[stop_count], null when empty
                        has_stops = True
                parents = 1 if first else width
                target = width * 2 if stop_count else width
                if not target <= parents * vocab < 2**31 or target > MAX_WINNERS:
                    return None
                # int32[num_req_slots, kv_len] at the first live column, original row stride.
                kv = table + slot_bytes * kv_starts[i] if indices else 0
                records.extend(
                    (
                        width,
                        leader,
                        tail,
                        stop_count,
                        stops,
                        prior,
                        rows_ptr,
                        kv,
                        workspace,
                        offsets[-1],
                    )
                )
                workspace += vocab_workspace_words(tiles, steps, parents, target)
            elif first:
                records.extend((prior, leader, width, offsets[-1]))
            else:
                start = kv_starts[i] if indices else 0
                prefix = prefixes.addresses[i]  # int64[width, depth]
                records.extend(
                    (prefix, prior, rows_ptr, width, leader, tail, start, offsets[-1])
                )
            offsets.append(offsets[-1] + width)
        row_offsets = list(range(num_requests + 1)) if first else offsets
        return BeamSegment(
            self.logits,
            records,
            offsets,
            row_offsets,
            priors,
            indices,
            kv_len,
            workspace,
            has_stops,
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
    """Cache a launch handle or None per device, spec and request storage mode."""

    def __init__(self, build):
        self.build = build
        self.modules = {}

    def __call__(self, device, *spec, use_request_table=False, prepared_only=False):
        key = device, *spec, use_request_table
        if prepared_only or key in self.modules:
            return self.modules.get(key)
        if torch.cuda.is_current_stream_capturing():
            return None

        try:
            self.modules[key] = self.build(device, *spec, use_request_table)
        except (ImportError, OSError, RuntimeError):
            logging.getLogger(__name__).warning(
                "Cannot prepare %s for %s", self.build.__name__, key, exc_info=True
            )
            self.modules[key] = None
        return self.modules[key]

    def prepare(self, device, *spec, allow_table_only=False):
        if device is None or torch.cuda.is_current_stream_capturing():
            return False
        inline = self(device, *spec)
        table = self(device, *spec, use_request_table=True)
        return inline is not None or (allow_table_only and table is not None)
