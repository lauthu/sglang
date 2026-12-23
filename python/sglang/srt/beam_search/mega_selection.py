# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Batched beam prefill and decode for trie and full-vocabulary selection."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.ops.gemm.beam.tiles import num_tiles
from sglang.kernels.ops.sampling.beam.common import (
    BeamProjection,
    CuteTrieSelection,
    CuteVocabSelection,
    valid,
)
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.joint_select import FinalSelect, SelectResult
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_cuda

if TYPE_CHECKING:
    from sglang.srt.beam_search.logits_capture import BeamLogitsCapture
    from sglang.srt.layers.logits_processor import LogitsMetadata

logger = logging.getLogger(__name__)


def mega_selection_enabled() -> bool:
    """Check the backend before importing CuTe DSL. HIP tensors also report is_cuda."""
    return (
        envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.get()
        and torch.version.hip is None
        and is_cuda()
    )


def _trie_decode_supported(
    vocab_size: int | None,
    *,
    trie_codebook_size: int,
    rows: int | None = None,
) -> bool:
    """Check the fused trie projection shape and supported architecture."""
    if (
        vocab_size is None
        or not 0 < vocab_size < 2**31
        or not mega_selection_enabled()
        or not 32 < trie_codebook_size <= 8192
    ):
        return False
    from sglang.kernels.ops.sampling.beam.common import supported_arch

    width = envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get()
    if width is not None and not 32 < width <= 2048:
        return False
    # All segments index the same projection. Check the full physical batch
    # even when selection runs separately for different decode steps.
    if rows is not None and (
        rows < 2
        or rows * max(trie_codebook_size, num_tiles(vocab_size)) >= 2**31
        or (width is not None and rows % width)
    ):
        return False
    return supported_arch()


def defer_mega_merge(
    hidden: torch.Tensor,
    metadata: LogitsMetadata,
    *,
    vocab_size: int,
    trie_codebook_size: int,
) -> bool:
    """Whether the selector can merge the LM head's online LSE tile statistics."""
    return (
        hidden.is_cuda
        and metadata.forward_mode.is_decode()
        and _trie_decode_supported(
            vocab_size, trie_codebook_size=trie_codebook_size, rows=hidden.shape[0]
        )
    )


class MegaSelectStep(msgspec.Struct, frozen=True):
    """Step signature shared by groups launched together."""

    depth: int
    final: bool
    kv_len: int


class MegaGroupResult(msgspec.Struct, frozen=True):
    selection: SelectResult | FinalSelect
    prefix_codes: torch.Tensor | None
    orphans: tuple[torch.Tensor, torch.Tensor] | None


class _SegmentedSelector:
    def __init__(self, vocab_size: int | None) -> None:
        self._vocab_size = vocab_size
        self._no_finish: dict[int, tuple[torch.Tensor, ...]] = {}

    def _empty_finish(self, tokens: torch.Tensor, width: int):
        # A selector is bound to one device and one candidate policy. The
        # immutable zero slots may be shared by outstanding scheduler ticks.
        if width not in self._no_finish:
            capacity = width if isinstance(self, MegaBeamSelector) else 2 * width
            ids = tokens.new_zeros(capacity)
            self._no_finish[width] = (
                tokens.new_full((), width),
                ids,
                ids,
                tokens.new_zeros(capacity, dtype=torch.float32),
                tokens.new_zeros(()),
            )
        return self._no_finish[width]

    def group_results(
        self,
        step: MegaSelectStep,
        widths: list[int],
        selected: CuteVocabSelection | CuteTrieSelection,
    ) -> tuple[list[MegaGroupResult], torch.Tensor]:
        # Split a whole field in one call. A singleton already owns its full view.
        def split(field):
            return (field,) if len(widths) == 1 else field.split_with_sizes(widths)

        tokens = split(selected.tokens)
        parents = split(selected.parent_idx)
        scores = split(selected.cum_logprobs)
        trie = isinstance(self, MegaBeamSelector)
        prefixes = split(selected.prefix_codes) if trie and not step.final else None
        # Only decode remaps KV, with one source and destination per beam.
        remap = selected.old_kv is not None
        if remap:
            old, new = split(selected.old_kv), split(selected.new_kv)
        results = []
        for i, width in enumerate(widths):
            if step.final:
                selection = FinalSelect(tokens[i], parents[i], scores[i])
            else:
                if trie or selected.num_survivors is None:
                    finish = self._empty_finish(tokens[i], width)
                else:
                    candidates = slice(
                        selected.cand_2w_offsets[i], selected.cand_2w_offsets[i + 1]
                    )
                    finish = (
                        selected.num_survivors[i],
                        selected.fin_tokens[candidates],
                        selected.fin_parent_idx[candidates],
                        selected.fin_cum_logprobs[candidates],
                        selected.num_finished[i],
                    )
                selection = SelectResult(tokens[i], parents[i], scores[i], *finish)
            prefix = prefixes[i] if prefixes else None
            orphans = (old[i], new[i]) if remap else None
            results.append(MegaGroupResult(selection, prefix, orphans))
        return results, selected.tokens

    def next_step(self, group: BeamGroup) -> MegaSelectStep:
        depth = group.num_generated
        final = group.next_step_is_final()
        kv_len = (
            group.leader.kv.kv_committed_len - group.prompt_len
            if depth and not final
            else 0
        )
        # Vocabulary decode has one kernel for all depths at a given KV length.
        if depth and isinstance(self, MegaVocabBeamSelector):
            depth = 1
        return MegaSelectStep(depth, final, kv_len)

    def select_segments(
        self,
        projection: BeamProjection,
        entries: Iterable[tuple[int, BeamGroup, int | None]],
        req_to_token: torch.Tensor | None = None,
    ):
        """Group by kernel signature, keeping physical leader and tail offsets."""
        by_step = {}
        for row, group, start in entries:
            if start is None:
                if not self.can_fuse_prefill(group):
                    continue
            elif not group.num_generated or not self.can_select(group):
                continue
            step = self.next_step(group)
            # Splitting a segment cannot make an unsupported decode shape valid.
            if step.depth:
                if isinstance(self, MegaBeamSelector):
                    if (step.depth, step.final, step.kv_len) not in (
                        (1, False, 1),
                        (2, True, 0),
                    ):
                        continue
                elif not 0 <= step.kv_len <= 256:
                    continue
            by_step.setdefault(step, []).append((row, group, start))

        def select(step, segment):
            rows, groups, starts = zip(*segment, strict=True)
            widths = [g.beam_width for g in groups]
            remap = step.kv_len > 0 and not step.final
            out = self.try_select(
                step,
                groups,
                projection=projection,
                leader_rows=rows,
                tail_starts=starts if step.depth else None,
                beam_widths=widths,
                cum_logprobs=[g.frontier_cum_logprobs for g in groups],
                final=step.final,
                req_to_token=req_to_token if remap else None,
                kv_rows=[g.all_rows for g in groups] if remap else None,
                kv_starts=[g.prompt_len for g in groups] if remap else None,
                kv_len=step.kv_len,
            )
            return self.group_results(step, widths, out) if out is not None else None

        return launch_mega_segments(by_step, select)


class MegaBeamSelector(_SegmentedSelector):
    """Cooperative trie selection with immutable indices prepared at startup."""

    def __init__(
        self, trie: BeamTrieConstraint, *, vocab_size: int | None = None
    ) -> None:
        super().__init__(vocab_size)
        self._config = trie.config
        codebook_size = trie.config.codebook_size
        self._metadata_by_depth = {}
        decode_ready = trie.root_mask.is_cuda and _trie_decode_supported(
            vocab_size, trie_codebook_size=codebook_size
        )
        if decode_ready or (
            vocab_size is not None
            and trie.root_mask.is_cuda
            and mega_selection_enabled()
            and 32 < codebook_size <= 16384
        ):
            from sglang.kernels.ops.sampling.beam.mega.trie import (
                prepare_trie_decode,
                prepare_trie_prefill,
            )
            from sglang.kernels.ops.sampling.beam.trie_metadata import (
                build_trie_metadata,
            )

            # Static masks and CSR are immutable for the selector's lifetime.
            # Build the search index here, before the first request.
            # D0 consumes raw logits and has its own shape constraints.
            depths = [1, 2] if decode_ready else []
            if prepare_trie_prefill(trie.root_mask.device, vocab_size):
                depths.insert(0, 0)
            masks = (
                trie.root_mask.view(1, codebook_size),
                trie.level1_masks,
                trie.level2_masks,
            )
            sparse = trie.level2_sparse
            for depth in depths:
                csr = None
                if depth == 2 and masks[depth] is None and sparse is not None:
                    csr = (
                        sparse.keys,
                        sparse.offsets,
                        sparse.values,
                        sparse.max_children,
                    )
                try:
                    metadata = build_trie_metadata(
                        child_masks=masks[depth],
                        sparse_csr=csr,
                        codebook_size=codebook_size,
                    )
                    if metadata is None:
                        logger.info(
                            "Skipping Mega trie depth %d (unsupported index)", depth
                        )
                        continue
                    if depth and not prepare_trie_decode(
                        trie.root_mask.device,
                        final=depth == 2,
                        sparse=csr is not None,
                    ):
                        logger.warning("Could not prepare Mega trie depth %d", depth)
                        continue
                    self._metadata_by_depth[depth] = metadata
                except torch.cuda.OutOfMemoryError:
                    # The compact index is optional and can exceed the size of
                    # the source CSR. Keep the original masks or CSR available.
                    logger.warning(
                        "Not enough memory for trie index at depth %d, using default selection",
                        depth,
                    )
            # The scheduler can launch decode on a different stream. Publish
            # the immutable indices once, before handing off to that stream.
            if self._metadata_by_depth:
                torch.cuda.current_stream(trie.root_mask.device).synchronize()

    def can_select(self, group: BeamGroup) -> bool:
        depth = group.num_generated
        # Small CUDA topk uses a different unstable tie order. This also
        # affects D0 and local trie topk when the codebook is small.
        return (
            32 < group.beam_width <= 2048
            and self._metadata_by_depth.get(depth) is not None
        )

    def can_fuse_prefill(self, group: BeamGroup) -> bool:
        return self.can_select(group)

    def try_select(self, step, groups, **inputs) -> CuteTrieSelection | None:
        metadata = self._metadata_by_depth.get(step.depth)
        if metadata is None:
            return None
        from sglang.kernels.ops.sampling.beam.mega.trie import _select_trie

        return _select_trie(
            **inputs,
            metadata=metadata,
            prefix_codes=[g.trie_prefix_codes for g in groups] if step.depth else None,
            token_start=self._config.token_start_for_depth(step.depth),
        )


class MegaVocabBeamSelector(_SegmentedSelector):
    """Cooperative selection from the original prefill and decode logits."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__(int(vocab_size))
        self._native_dtypes: set[torch.dtype] = set()
        self._prefill_ready = False
        if mega_selection_enabled() and envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.get():
            from sglang.kernels.ops.sampling.beam.mega.vocab import (
                prepare_native_decode,
                prepare_vocab_prefill,
            )

            device = torch.device("cuda", torch.cuda.current_device())
            self._prefill_ready = prepare_vocab_prefill(
                device, torch.float32, self._vocab_size
            )
            width = envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get()
            if width is None or 32 < width <= 256:
                # Even when shared context is requested, the batch or the
                # attention backend can decline it. That forward emits FP32.
                dtypes = [torch.float32]
                if envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get():
                    dtypes.append(torch.bfloat16)
                for dtype in dtypes:
                    if prepare_native_decode(device, dtype, self._vocab_size):
                        self._native_dtypes.add(dtype)
        # Token IDs are encoded as parent * vocab_size + token in int32.
        self._width_limit = min(2048, (2**31 - 1) // vocab_size)

    def can_select(self, group: BeamGroup) -> bool:
        # The native small-k topk sort has a different tie order.
        if group.num_generated:
            return bool(self._native_dtypes) and 32 < group.beam_width <= min(
                256, self._width_limit
            )
        return (
            32 < group.beam_width <= self._width_limit
            and 2 * group.beam_width <= self._vocab_size
        )

    def can_fuse_prefill(self, group: BeamGroup) -> bool:
        return (
            self._prefill_ready
            and self.can_select(group)
            and (
                group.beam_width <= 1024
                or group.next_step_is_final()
                or group.stop_token_ids.numel() == 0
            )
        )

    def try_select(self, step, groups, **inputs) -> CuteVocabSelection | None:
        from sglang.kernels.ops.sampling.beam.mega.vocab import _select_vocab

        return _select_vocab(
            **inputs,
            first_step=step.depth == 0,
            stop_token_ids=None if step.final else [g.stop_token_ids for g in groups],
        )


def launch_mega_segments(entries_by_step, select):
    """Try all compatible requests in one selection launch.

    Each segment is a slice of request groups, one group per request.
    Row IDs stay relative to the full projection.

    A pre-launch rejection (for example an insufficient resident grid) leaves
    KV untouched. Retry only that range at a smaller size. A singleton that
    still declines goes through the ordinary per-request fallback.
    """
    for step, entries in entries_by_step.items():
        pending = [entries] if entries else []
        while pending:
            segment = pending.pop()
            output = select(step, segment)
            if output is not None:
                yield step, segment, output
            elif len(segment) > 1:
                # Visit the left half first. Never retry the whole suffix after
                # a failed singleton, even if every request in the batch declines.
                mid = len(segment) // 2
                pending.extend((segment[mid:], segment[:mid]))


def try_mega_prefill(selector, leaders, capture: BeamLogitsCapture):
    """Select eligible D0 leaders before spawning members in scheduler order."""
    if (
        selector is None
        or not leaders
        or capture.leader_normalizer is not None
        or selector._vocab_size is None
    ):
        return {}
    projection = BeamProjection.from_views(
        capture.leader_logits,
        columns=selector._vocab_size,
        dtype=torch.float32,
        first=True,
    )
    if projection is None:
        return {}
    if isinstance(selector, MegaVocabBeamSelector):
        from sglang.kernels.ops.sampling.beam.mega.vocab import native_layout_ready

        if not native_layout_ready(projection.logits, first=True):
            return {}
    entries = ((pos, req.beam_group, None) for req, pos in leaders)
    return {
        pos: result
        for _, segment, (results, _) in selector.select_segments(projection, entries)
        for (pos, _, _), result in zip(segment, results, strict=True)
    }


def decode_projection(
    selector: MegaBeamSelector | MegaVocabBeamSelector,
    capture: BeamLogitsCapture,
) -> BeamProjection | None:
    """Validate and rejoin K1 views once, before splitting groups or writing KV."""
    leader, tail = capture.leader_logits, capture.tail_logits
    stats = capture.tile_stats
    vocab = selector._vocab_size
    if vocab is None or tail is None or leader.ndim != 2 or tail.ndim != 2:
        return None
    if isinstance(selector, MegaVocabBeamSelector):
        from sglang.kernels.ops.sampling.beam.mega.vocab import native_layout_ready

        if (
            stats is not None
            or capture.leader_normalizer is not None
            or leader.dtype not in selector._native_dtypes
            or not native_layout_ready(leader)
        ):
            return None
        return BeamProjection.from_views(
            leader, tail, vocab, leader.dtype, allow_padded=True
        )

    if not valid(
        stats,
        leader.device,
        torch.int64,
        (leader.size(0) + tail.size(0), num_tiles(vocab)),
    ):
        return None
    return BeamProjection.from_views(
        leader, tail, selector._config.codebook_size, torch.float32, tile_stats=stats
    )
