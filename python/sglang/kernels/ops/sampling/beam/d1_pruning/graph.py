# SPDX-License-Identifier: Apache-2.0
"""Certified D1 projection and conditional graph capture. Selection and KV writes stay outside the graph."""

from __future__ import annotations

from functools import partial
from math import prod
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.gemm.beam.tiles import LM_HEAD_TILE_M, LM_HEAD_TILE_N, num_tiles
from sglang.kernels.ops.sampling.beam.common import BLOCK

if TYPE_CHECKING:
    from sglang.kernels.ops.sampling.beam.trie_metadata import _TrieMetadata


BATCHED_MAJORS = (9, 10)

# The 1/128 score margin covers up to 13 nontrivial FP32 rescalings
# after the tile LSE. Each thread starts with one exact tile, then
# merges up to five more before the warp (5) and CTA (3) butterflies.
_MAX_TILES = (1 + 13 - 5 - 3) * BLOCK


def _sid_tiles(token_start: int, codebook_size: int) -> range:
    """Keep boundary tiles intact, even if only one column belongs to D1."""
    start = token_start + codebook_size
    return range(start // LM_HEAD_TILE_N, num_tiles(start + codebook_size))


def supports_d1_projection(
    width: int, hidden_size: int, vocab_size: int, token_start: int, codebook_size: int
) -> bool:
    # Two row tiles are the minimum retained cluster on SM90/SM100.
    # BF16 gathers use 128-bit vectors. Require at least one tile to skip.
    return (
        2 * LM_HEAD_TILE_M < width <= 2048
        and hidden_size > 0
        and hidden_size % 8 == 0
        and 32 < codebook_size <= 8192
        and 0 <= token_start <= vocab_size - 3 * codebook_size
        and len(_sid_tiles(token_start, codebook_size))
        < num_tiles(vocab_size)
        <= _MAX_TILES
    )


def supports_layout(widths, depths, hidden, vocab, token_start, codes, major) -> bool:
    """Check the exact layout before allocating or capturing either graph."""
    return (
        (major in BATCHED_MAJORS or (major == 12 and len(widths) == 1))
        and len(widths) == len(depths)
        and 1 in depths
        and sum(widths) * max(codes, hidden, num_tiles(vocab)) < 2**31
        and all(
            supports_d1_projection(w, hidden, vocab, token_start, codes)
            if depth == 1
            else depth == 2 and 32 < w <= 2048
            for w, depth in zip(widths, depths, strict=True)
        )
    )


def retained_rows(width: int, major: int) -> int:
    """Round half the frontier to a whole GEMM row group, ties to even."""
    # SM90 and SM100 schedule pairs of CTAs, SM120 schedules single CTAs.
    grain = LM_HEAD_TILE_M * (1 if major == 12 else 2)
    return grain * round(width / (2 * grain))


def supports_conditional_graphs() -> bool:
    return hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node") and hasattr(
        torch.cuda.CUDAGraph, "end_capture_to_conditional_node"
    )


def _padded(rows):
    return (rows + LM_HEAD_TILE_M - 1) // LM_HEAD_TILE_M * LM_HEAD_TILE_M


def _check_weights(weight):
    # Check immutable weights once per workspace. Hidden values and priors are
    # checked by the GPU on each replay.
    # |hidden| <= 128 on the certified route. For the expanded range,
    # bound the absolute dot product by 2**27, far below the 1e10 mask.
    # Keep all previously admitted widths and reject NaN/Inf as before.
    limit = max(1, (1 << 20) // weight.shape[1])
    low, high = torch.aminmax(weight)
    if not bool((low.float() >= -limit) & (high.float() <= limit)):
        raise ValueError("LM-head weights outside the D1 pruning range")


def _check_projection(weight, metadata):
    if (
        not supports_conditional_graphs()
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or metadata.csr is not None
        or metadata.depth != 1
        or metadata.ptr.shape != (metadata.codebook_size + 1,)
        or metadata.ptr.device != weight.device
    ):
        raise ValueError("Unsupported D1 projection")


def _preparation_errors():
    # CuTe may reject an unsupported layout with a static assertion. Only
    # catch it during private setup, never after submitting live work.
    errors = (
        AssertionError,
        AttributeError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    )
    try:
        from cutlass.base_dsl.common import DSLBaseError
    except ImportError:
        return errors
    return (*errors, DSLBaseError)


def _use_dense_sid(major, codes):
    # Limit the dense writeback to the measured SM100 codebooks. At least
    # one codebook follows D1, so even its last 128-column tile is complete.
    return major == 10 and codes in (4096, 8192)


def _views(widths, depths, hidden, vocab, token_start, codes, major):
    """Byte offsets for shared projection buffers. Keep every allocation TMA aligned."""
    d1 = [w for w, d in zip(widths, depths, strict=True) if d == 1]
    n = sum(widths)
    tiles = num_tiles(vocab)
    band = len(_sid_tiles(token_start, codes))
    kept = [retained_rows(w, major) for w in d1]
    tail = max(_padded(w) - k for w, k in zip(d1, kept, strict=True))
    # All retained rows project together. After verification, ordered IFs
    # reuse that same storage for one group's omitted rows at a time.
    capacity = max(sum(kept), tail)
    offset = 0
    views = {}

    def add(name, shape, dtype):
        nonlocal offset
        length = prod(shape) * dtype.itemsize
        views[name] = (offset, length, dtype, shape)
        offset += (length + 255) // 256 * 256

    add("sid", (n, codes), torch.float32)
    packed = len(widths) > 1
    if packed:
        add("packed_stats", (n, tiles), torch.int64)
        # The final inverse gather writes stats after all scratch uses.
        scratch = offset
        add("stats", (n, tiles), torch.int64)
        end = offset
        offset = scratch
    add("hidden", (n, hidden), torch.bfloat16)
    add("first", (sum(d1), band), torch.int64)
    if not packed:
        scratch = offset
        # Until Bound finishes, the final statistics and retained-row
        # buffers are free to hold a tile-aligned BF16 band.
        if _use_dense_sid(major, codes) and band * LM_HEAD_TILE_N != codes:
            add("band", (n, band * LM_HEAD_TILE_N), torch.bfloat16)
        end = offset
        offset = scratch
        add("stats", (n, tiles), torch.int64)
    add("compact", (capacity, hidden), torch.bfloat16)
    add("rest", (capacity, tiles - band), torch.int64)
    return views, max(end, offset)


def workspace_bytes(widths, depths, hidden, vocab, token_start, codes, major):
    """Peak shared storage, excluding graph-private routing vectors."""
    return _views(widths, depths, hidden, vocab, token_start, codes, major)[1]


class D1Workspace:
    """Owned by one model epoch and one stream. Consume outputs before reuse."""

    def __init__(self, weight, capacity_bytes):
        _check_weights(weight)
        self.weight = weight
        self.stream = torch.cuda.current_stream(weight.device)
        self.nbytes = capacity_bytes
        self.storage = torch.empty(
            capacity_bytes, device=weight.device, dtype=torch.uint8
        )
        self._kernels = {}

    def tensors(self, weight, views, required):
        if (
            required > self.nbytes
            or self.weight.data_ptr() != weight.data_ptr()
            or self.weight.device != weight.device
            or self.weight.shape != weight.shape
            or self.stream != torch.cuda.current_stream(weight.device)
        ):
            raise ValueError("Mismatched D1 workspace")
        return {
            name: self.storage[start : start + length].view(dtype).view(shape)
            for name, (start, length, dtype, shape) in views.items()
        }

    def bind(self, first_tile, kernel, blocks, *tensors, **options):
        """Compile each static row kernel ABI once for all prepared layouts."""
        from sglang.kernels.ops.sampling.beam.launch import bind_row_kernel

        # RankParents and PruningRestore store only static integer parameters.
        owner = kernel.__self__
        key = (
            type(owner),
            tuple(sorted(vars(owner).items())),
            kernel.__name__,
            first_tile,
            blocks,
            tuple(options.items()),
            tuple((t.dtype, t.shape, t.stride()) for t in tensors),
        )
        if key not in self._kernels:
            self._kernels[key] = bind_row_kernel(
                kernel, blocks, *tensors, **options
            ).func
        return partial(self._kernels[key], tensors)


class _ProjectionGraph:
    """Warm and capture a single-stream projection with independent conditional repairs."""

    def __init__(self, weight, widths, depths, token_start, metadata, workspace):
        vocab, hidden = weight.shape
        self.major, _ = torch.cuda.get_device_capability(weight.device)
        layout = (
            widths,
            depths,
            hidden,
            vocab,
            token_start,
            metadata.codebook_size,
            self.major,
        )
        if not supports_layout(*layout):
            raise ValueError("Unsupported D1 projection layout")
        _check_projection(weight, metadata)
        views, required = _views(*layout)
        self.weight = weight
        self.workspace = workspace or D1Workspace(weight, required)
        self.stream = self.workspace.stream
        self.buffers = self.workspace.tensors(weight, views, required)
        self.hidden = self.buffers["hidden"].zero_()
        self.logits, self.stats = self.buffers["sid"], self.buffers["stats"]

    def _build(self, widths, token_start, metadata, project):
        """Bind one SID pass, one retained projection and per-request repairs.

        A single request passes no physical indices to row kernels. Batched
        projection packs D1 before D2 and restores order after repair.
        """
        from sglang.kernels.ops.gemm.beam.d1_projection import bind_remaining_projection
        from sglang.kernels.ops.sampling.beam.d1_pruning.rank import (
            RANK_THREADS,
            RankParents,
        )
        from sglang.kernels.ops.sampling.beam.d1_pruning.restore import PruningRestore

        weight = self.weight
        device = weight.device
        major = self.major
        codes = metadata.codebook_size
        band = _sid_tiles(token_start, codes)
        lo, hi = band.start * LM_HEAD_TILE_N, band.stop * LM_HEAD_TILE_N
        tiles = self.stats.shape[1]
        n, m = len(self.hidden), sum(widths)
        kept = tuple(retained_rows(w, major) for w in widths)
        k = sum(kept)
        # Routing state is private even when several graphs share a workspace.
        self.prefix = torch.zeros((m, 1), dtype=torch.int64, device=device)
        self.prior = torch.zeros(m, dtype=torch.float32, device=device)
        self.routes = torch.empty(len(widths), dtype=torch.int32, device=device)
        ids = tuple(torch.arange(w, device=device, dtype=torch.int32) for w in widths)
        bind = partial(self.workspace.bind, band.start)
        buffers = self.buffers
        first, compact, rest = buffers["first"], buffers["compact"], buffers["rest"]
        packed = "packed_stats" in buffers
        if packed:
            self.kept, self.ids = kept, ids
            stats = buffers["packed_stats"]
            inverse = self.source.argsort().int()
            after = (partial(torch.index_select, stats, 0, inverse, out=self.stats),)
        else:
            self.route, self.kept, self.ids = self.routes, kept[0], ids[0]
            stats = self.stats
            after = ()

        invalid = torch.empty_like(self.routes)
        scratch = self.prefix.new_zeros(len(widths))
        branches = torch.empty((len(widths), 2), device=device, dtype=torch.uint8)
        d1_start = token_start + codes
        main = [project(slice(m), weight[lo:hi], first, d1_start - lo), invalid.zero_]
        # Only unaligned single requests materialize a padded band.
        projected = self.logits
        if "band" in buffers:
            offset = d1_start - lo
            projected = buffers["band"][:, offset : offset + codes]
        verify, fallbacks, shift_parts = [], [], []
        trie = metadata.ptr, metadata.children
        row = dest = 0
        for i, (w, keep, order) in enumerate(zip(widths, kept, ids, strict=True)):
            r = slice(row, row + w)
            dst = slice(dest, dest + keep)
            tail = _padded(w) - keep
            x = self.hidden[r]
            physical = (self.source[r],) if packed else ()
            scores = (self.logits, self.prefix[r], self.prior[r], *trie)
            rank = RankParents(w, keep, codes)
            restore = PruningRestore(tiles, band.start, len(band), keep)
            upper = self.prior.new_empty(w)
            if not packed:
                self._upper = upper
            cutoff = self.prior.new_empty(1)
            bad = invalid[i : i + 1]
            # Four lane corrections share each word. Padded rows stay at zero.
            shifts = self.routes.new_zeros(_padded(w) // 4)
            shift_parts.append(shifts[: keep // 4])
            main.append(
                bind(rank.sid_bound, w, projected, *scores, x, upper, bad, *physical)
            )
            main.append(
                bind(
                    rank.rank_and_gather,
                    (w * 32 + RANK_THREADS - 1) // RANK_THREADS,
                    upper,
                    x,
                    compact[dst],
                    order,
                    cutoff,
                    shifts,
                    *physical,
                    threads=RANK_THREADS,
                )
            )
            verify.append(
                bind(
                    restore.restore_count_and_route,
                    w,
                    order,
                    first[r],
                    rest[dst],
                    stats[r],
                    *scores,
                    cutoff,
                    bad,
                    self.routes[i : i + 1],
                    scratch[i : i + 1],
                    branches[i],
                    *physical,
                )
            )
            # Invalid inputs run full K1. Uncertain cutoffs complete only
            # omitted parents. Each IF reuses the retained workspace.
            full = project(r, weight, stats[r], d1_start)
            missing, omitted = rest[:tail], compact[:tail]
            gather = bind(restore.gather_omitted, tail, order, x, omitted)
            complete = bind_remaining_projection(
                omitted, weight[:lo], weight[hi:], missing, shifts[keep // 4 :], major
            )
            patch = bind(
                restore.patch_omitted, w - keep, order, first[r], missing, stats[r]
            )
            fallbacks.extend(((full,), (gather, *complete, patch)))
            row += w
            dest += keep

        # A single identity group feeds the rank kernel's corrections
        # directly into GEMM, including on SM120. Packed SM100 needs none.
        corrected = None if packed else shift_parts[0]
        if packed and major == 9:
            corrected = self.routes.new_empty(k // 4)
            main.append(partial(torch.cat, shift_parts, out=corrected))
        main.extend(
            bind_remaining_projection(
                compact[:k], weight[:lo], weight[hi:], rest[:k], corrected, major
            )
        )
        if n > m:
            main.append(project(slice(m, n), weight, stats[m:], d1_start + codes))
        self._main = (*main, *verify)
        self._fallbacks = tuple(fallbacks)
        self._after = after
        self._predicates = branches.flatten().view(torch.bool)
        self._capture(self._predicates, after)

    def _capture(self, predicates, after=()):
        side = torch.cuda.Stream(device=self.weight.device)
        side.wait_stream(self.stream)
        try:
            with torch.cuda.stream(side):
                # Warm up every launch, including the mutually exclusive branches.
                for sequence in (self._main, *self._fallbacks, after):
                    for launch in sequence:
                        launch()
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph, stream=side):
                    for launch in self._main:
                        launch()
                    for predicate, sequence in zip(
                        predicates.unbind(), self._fallbacks, strict=True
                    ):
                        self._graph.begin_capture_to_if_node(predicate)
                        try:
                            for launch in sequence:
                                launch()
                        finally:
                            self._graph.end_capture_to_conditional_node()
                    for launch in after:
                        launch()
        finally:
            self.stream.wait_stream(side)


class D1ProjectionGraph(_ProjectionGraph):
    """Single-request D1 projection in the original physical row order.

    The verifier enables at most one conditional body. Invalid inputs run
    full projection, uncertain cutoffs complete the omitted parents and
    certified cutoffs skip both bodies. All routes expose the ordinary
    SID and packed-statistics layout to Mega, which owns the only KV write.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        width: int,
        token_start: int,
        metadata: _TrieMetadata,
        *,
        workspace: D1Workspace | None = None,
    ):
        from sglang.kernels.ops.gemm.beam.d1_projection import (
            bind_dense_sid,
            bind_sid_projection,
        )

        super().__init__(weight, (width,), (1,), token_start, metadata, workspace)
        codes = metadata.codebook_size
        depths = self.stats.new_ones(width)

        def project(_rows, weights, stats, sid_start):
            # The invalid-input branch projects the entire vocabulary.
            if _use_dense_sid(self.major, codes) and len(weights) < len(weight):
                return bind_dense_sid(
                    self.hidden, weights, stats, self.buffers.get("band", self.logits)
                )
            # The ordinary SID sink adds depth * codes itself.
            return bind_sid_projection(
                self.hidden, weights, stats, self.logits, depths, sid_start - codes
            )

        self._build((width,), token_start, metadata, project)

    def replay(self, hidden, prefixes, priors) -> tuple[torch.Tensor, torch.Tensor]:
        """The caller consumes these views before the next serial replay."""
        self.hidden.copy_(hidden)
        self.prefix.copy_(prefixes[0])
        self.prior.copy_(priors[0])
        self._graph.replay()
        return self.logits, self.stats
