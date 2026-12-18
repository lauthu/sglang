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
"""Two-stage MegaBeamSelection runtime hooks (`SGLANG_ENABLE_BEAM_MEGA_SELECTION`).

Owns the non-trie Stage-1 LM-head dispatch (`beam_vocab_logits`) and the Stage-2
batched coordinator adapters (`MegaBeamSelector` and `MegaVocabBeamSelector`).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import msgspec
import torch

from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.joint_select import FinalSelect, SelectResult
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_cuda

if TYPE_CHECKING:
    from sglang.kernels.ops.sampling.mega_beam_select import CuteTrieSelection
    from sglang.kernels.ops.sampling.mega_vocab_select import CuteVocabSelection
    from sglang.srt.beam_search.logits_capture import BeamLogitsCapture
    from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

logger = logging.getLogger(__name__)


def mega_selection_enabled() -> bool:
    """Check the backend before importing CuTe DSL. HIP tensors also report is_cuda."""
    return (
        envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.get()
        and torch.version.hip is None
        and is_cuda()
    )


def _single_kernel_enabled(
    vocab_size: Optional[int],
    *,
    trie_codebook_size: Optional[int],
    rows: Optional[int] = None,
) -> bool:
    if (
        vocab_size is None
        or not 2 <= vocab_size < 2**31
        or not mega_selection_enabled()
    ):
        return False
    # The vocabulary projection vectorizes eight BF16 columns per store.
    if trie_codebook_size is None and vocab_size % 8:
        return False
    # Only supported trie levels can consume unmerged K1 tile statistics.
    trie = trie_codebook_size is not None
    if trie and not 1 < trie_codebook_size <= 8192:
        return False
    width = envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get()
    max_width = 2048 if trie else 256
    if width is not None and not 1 < width <= max_width:
        return False
    from sglang.kernels.ops.sampling._single_beam import num_tiles, supported_arch

    # K1 owns the entire physical batch. A selector launch only owns a
    # subset of the groups, so its descriptor limit does not bound K1 rows.
    tiles = num_tiles(vocab_size)
    if rows is not None:
        if rows < 2 or rows * max(tiles, trie_codebook_size or 0) >= 2**31:
            return False
        if width is not None and rows % width:
            return False
    return supported_arch()


def _uses_tiled_vocab_head(vocab_size: int, rows: int) -> bool:
    """Preserve the projection and rounding of already deployed Mega batches.

    New decode shapes keep the model's native GEMM and fuse row_logsumexp
    into selection. Switching GEMM or reduction trees can change beam order.
    """
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.sampling._single_beam import MAX_GROUPS, NUM_TILES

    width = envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get() or 256
    return (
        current_arch().is_sm(12, 0)
        and vocab_size == NUM_TILES * 128
        and rows <= width * MAX_GROUPS
        and envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get()
    )


def _prepare_single_kernel(
    vocab_size: Optional[int],
    *,
    trie_codebook_size: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> bool:
    """Calibrate FP32 reductions at startup, outside the scheduler's launch half."""
    if not _single_kernel_enabled(vocab_size, trie_codebook_size=trie_codebook_size):
        return False
    from sglang.kernels.ops.sampling._single_beam import get_reduction_mode, num_tiles

    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    mode = get_reduction_mode(
        device, pack_tile_max=trie_codebook_size is None, n_tiles=num_tiles(vocab_size)
    )
    if mode is not None:
        return True
    logger.warning(
        "No unique matching beam reduction on %s, using default selection", device
    )
    return False


def defer_mega_merge(
    hidden: torch.Tensor,
    metadata: LogitsMetadata,
    *,
    vocab_size: int,
    trie_codebook_size: Optional[int] = None,
) -> bool:
    """Leave K1 statistics in row order for segmented decode selection."""
    return (
        hidden.is_cuda
        and metadata.forward_mode.is_decode()
        and _single_kernel_enabled(
            vocab_size, trie_codebook_size=trie_codebook_size, rows=hidden.shape[0]
        )
    )


def can_fuse_beam_vocab_logits(
    processor: LogitsProcessor, logits_metadata: LogitsMetadata
) -> bool:
    """Lightweight pre-dispatch check for fused non-trie Stage-1 LM-head projection."""
    from sglang.srt.layers.logits_processor import LogitsProcessor

    return (
        logits_metadata.logits_in_lm_head_dtype
        and mega_selection_enabled()
        # Subclasses may mask padding, rescale logits, or override the projection.
        and type(processor) is LogitsProcessor
        and not logits_metadata.forward_mode.is_target_verify()
        and processor.beam_trie_output_head is None
        and not processor.do_tensor_parallel_all_gather
        and not processor.do_tensor_parallel_all_gather_dp_attn
        and not processor.use_fp32_lm_head
        and not processor.use_fp32_lm_head_output
        and processor.rl_on_policy_target is None
    )


def beam_vocab_logits(
    processor: LogitsProcessor,
    hidden_states: torch.Tensor,
    lm_head: VocabParallelEmbedding,
    logits_metadata: LogitsMetadata,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """Fused BF16 LM-head + online LSE + tile-max for non-trie beam decode batches."""
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if (
        not hidden_states.is_cuda
        or not can_fuse_beam_vocab_logits(processor, logits_metadata)
        or not isinstance(lm_head, VocabParallelEmbedding)
        or (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        or should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)
    ):
        return None

    if logits_metadata.forward_mode.is_decode() and not _uses_tiled_vocab_head(
        processor.vocab_size, hidden_states.shape[0]
    ):
        return None

    from sglang.kernels.ops.gemm.vocab_head_projection import (
        fused_vocab_head_project,
        fused_vocab_head_projection_supported,
    )

    if not fused_vocab_head_projection_supported(
        hidden_states, lm_head.weight, processor.vocab_size
    ):
        return None

    out_buf = None
    backing = logits_metadata.next_token_logits_buffer
    has_softcap = (
        processor.final_logit_softcapping is not None
        and processor.final_logit_softcapping > 0.0
    )
    out_dtype = torch.float32 if has_softcap else torch.bfloat16
    if (
        backing is not None
        and backing.is_contiguous()
        and backing.device == hidden_states.device
    ):
        flat = backing.view(out_dtype).reshape(-1)
        numel = hidden_states.shape[0] * processor.vocab_size
        if flat.numel() >= numel:
            out_buf = flat[:numel].view(hidden_states.shape[0], processor.vocab_size)

    deferred = not has_softcap and defer_mega_merge(
        hidden_states, logits_metadata, vocab_size=processor.vocab_size
    )
    if logits_metadata.forward_mode.is_decode() and not deferred:
        # The original vocabulary selector computes its own logsumexp. Avoid
        # producing tile statistics and a merged normalizer it cannot use.
        return None
    logits, stats = fused_vocab_head_project(
        hidden_states,
        lm_head.weight,
        vocab_size=processor.vocab_size,
        logit_scale=processor.logit_scale,
        softcap=processor.final_logit_softcapping,
        out_logits=out_buf,
        defer_merge=deferred,
    )
    return (logits, None, stats) if deferred else (logits, stats, None)


class MegaSelectStep(msgspec.Struct, frozen=True):
    """Step signature shared by groups launched together."""

    depth: int
    final: bool
    kv_len: int


class MegaGroupResult(msgspec.Struct, frozen=True):
    selection: Union[SelectResult, FinalSelect]
    prefix_codes: Optional[torch.Tensor]
    orphans: Optional[Tuple[torch.Tensor, torch.Tensor]]


class _NoFinishFieldsCache:
    """Per-(beam_width, num_candidates) cached zero tensors when no beam finishes."""

    def __init__(self) -> None:
        self._fields: Dict[Tuple[int, int], Tuple[torch.Tensor, ...]] = {}

    def build(
        self,
        *,
        tokens: torch.Tensor,
        parent_idx: torch.Tensor,
        cum_logprobs: torch.Tensor,
        beam_width: int,
        fin_capacity: int,
    ) -> SelectResult:
        key = (beam_width, fin_capacity)
        if key not in self._fields:
            device = tokens.device
            self._fields[key] = (
                torch.full((), beam_width, dtype=torch.int64, device=device),
                torch.zeros(fin_capacity, dtype=torch.int64, device=device),
                torch.zeros(fin_capacity, dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.int64, device=device),
            )
        num_survivors, fin_ids, fin_scores, num_finished = self._fields[key]
        return SelectResult(
            next_tokens=tokens,
            parent_idx=parent_idx,
            new_cum_logprobs=cum_logprobs,
            num_survivors=num_survivors,
            fin_tokens=fin_ids,
            fin_parent_idx=fin_ids,
            fin_cum_logprobs=fin_scores,
            num_finished=num_finished,
        )


def _group_orphans(
    old_kv: Optional[torch.Tensor],
    new_kv: Optional[torch.Tensor],
    row_offsets: Sequence[int],
    beams: slice,
    group_idx: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if old_kv is None or new_kv is None:
        return None
    frontier_rows = slice(row_offsets[group_idx], row_offsets[group_idx + 1])
    return old_kv[frontier_rows], new_kv[beams]


class MegaBeamSelector:
    """Segmented trie selection with a CuTe fallback for D0."""

    def __init__(
        self, trie: BeamTrieConstraint, *, vocab_size: Optional[int] = None
    ) -> None:
        from sglang.kernels.ops.sampling.mega_beam_select import trie_decode_width_limit

        self._trie = trie
        self._vocab_size = vocab_size
        codebook_size = trie.config.codebook_size
        self._child_masks = [
            trie.root_mask.view(1, codebook_size),
            trie.level1_masks,
            trie.level2_masks,
        ]
        self._sparse_level2 = (
            (
                trie.level2_sparse.keys,
                trie.level2_sparse.offsets,
                trie.level2_sparse.values,
                trie.level2_sparse.max_children,
            )
            if trie.level2_sparse is not None
            else None
        )
        self._prefill_supported = trie_decode_width_limit(codebook_size) >= 1
        self._no_finish = _NoFinishFieldsCache()
        self._single_metadata = {}
        decode_ready = _prepare_single_kernel(
            vocab_size, trie_codebook_size=codebook_size, device=trie.root_mask.device
        )
        if decode_ready or (
            vocab_size is not None
            and trie.root_mask.is_cuda
            and mega_selection_enabled()
            and 1 < codebook_size <= 16384
        ):
            from sglang.kernels.ops.sampling._single_beam_trie import (
                build_single_trie_metadata,
                prepare_trie_prefill,
            )

            # Static masks and CSR are immutable for the selector's lifetime.
            # Build the search index here, before the first request.
            # D0 consumes raw logits, so failure of a decode-only K1
            # calibration must not disqualify a matching prefill tree.
            depths = [1, 2] if decode_ready else []
            if prepare_trie_prefill(trie.root_mask.device, vocab_size):
                depths.insert(0, 0)
            for depth in depths:
                masks = self._child_masks[depth]
                try:
                    self._single_metadata[depth] = build_single_trie_metadata(
                        child_masks=masks,
                        sparse_csr=(
                            self._sparse_level2
                            if depth == 2 and masks is None
                            else None
                        ),
                        codebook_size=codebook_size,
                    )
                except torch.cuda.OutOfMemoryError:
                    # The compact index is optional and can exceed the size of
                    # the source CSR. Keep the original masks or CSR available.
                    logger.warning(
                        "Not enough memory for trie index at depth %d, using default selection",
                        depth,
                    )
            # The scheduler can launch decode on a different stream. Publish
            # the immutable indices once, before handing off to that stream.
            if self._single_metadata:
                torch.cuda.current_stream(trie.root_mask.device).synchronize()

    def can_select(self, group: BeamGroup) -> bool:
        depth = group.num_generated
        if depth == 0:
            # The prefill kernel expands one leader row regardless of beam width.
            return self._prefill_supported
        return (
            1 < group.beam_width <= 2048
            and self._single_metadata.get(depth) is not None
        )

    def can_fuse_prefill(self, group: BeamGroup) -> bool:
        return self._single_metadata.get(0) is not None and 1 < group.beam_width <= 2048

    def next_step(self, group: BeamGroup) -> MegaSelectStep:
        depth = group.num_generated
        final = group.next_step_is_final()
        kv_len = (
            group.leader.kv.kv_committed_len - group.prompt_len
            if depth > 0 and not final
            else 0
        )
        return MegaSelectStep(depth=depth, final=final, kv_len=kv_len)

    def prepare_prefill_inputs(
        self,
        leader_logits: torch.Tensor,
        leader_normalizer: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        if leader_normalizer is not None:
            return None
        config = self._trie.config
        logits = leader_logits.float()
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        start = config.token_start_for_depth(0)
        code_logits = logits[:, start : start + config.codebook_size]
        return code_logits, torch.nn.functional.pad(lse, (1, 0))

    def select_prefill(self, group, logits, normalizer):
        from sglang.kernels.ops.sampling.mega_beam_select import (
            cutedsl_select_trie_beams,
        )

        step = self.next_step(group)
        config = self._trie.config
        selected = cutedsl_select_trie_beams(
            leader_logits=logits,
            leader_normalizer=normalizer,
            leader_rows=[0],
            beam_widths=[group.beam_width],
            cum_logprobs=group.frontier_cum_logprobs,
            prefix_codes=group.trie_prefix_codes,
            depth=0,
            codebook_size=config.codebook_size,
            token_start=config.token_start_for_depth(0),
            final=step.final,
            child_masks=self._child_masks[0],
        )
        return self.group_results(step, [group], selected)

    def try_select(self, step, groups, **inputs) -> Optional[CuteTrieSelection]:
        metadata = self._single_metadata.get(step.depth)
        if metadata is None or (
            step.depth == 0 and inputs["leader_logits"].shape[1] != self._vocab_size
        ):
            return None
        from sglang.kernels.ops.sampling._single_beam_trie import try_select_single_trie

        config = self._trie.config
        masks = self._child_masks[step.depth]
        return try_select_single_trie(
            **inputs,
            metadata=metadata,
            prefix_codes=[g.trie_prefix_codes for g in groups] if step.depth else None,
            depth=step.depth,
            codebook_size=config.codebook_size,
            token_start=config.token_start_for_depth(step.depth),
            child_masks=masks,
            sparse_csr=self._sparse_level2 if masks is None else None,
        )

    def group_results(
        self,
        step: MegaSelectStep,
        groups: Sequence[BeamGroup],
        selected: CuteTrieSelection,
    ) -> Tuple[List[MegaGroupResult], torch.Tensor]:
        results = []
        for i, group in enumerate(groups):
            beams = slice(selected.offsets[i], selected.offsets[i + 1])
            tokens = selected.tokens[beams]
            parent_idx = selected.parent_idx[beams]
            scores = selected.cum_logprobs[beams]
            selection = (
                FinalSelect(tokens=tokens, parent_idx=parent_idx, cum_logprobs=scores)
                if step.final
                else self._no_finish.build(
                    tokens=tokens,
                    parent_idx=parent_idx,
                    cum_logprobs=scores,
                    beam_width=group.beam_width,
                    fin_capacity=group.beam_width,
                )
            )
            results.append(
                MegaGroupResult(
                    selection=selection,
                    prefix_codes=None if step.final else selected.prefix_codes[beams],
                    orphans=_group_orphans(
                        selected.old_kv,
                        selected.new_kv,
                        selected.row_offsets,
                        beams,
                        i,
                    ),
                )
            )
        return results, selected.tokens


class MegaVocabBeamSelector:
    """Segmented vocabulary selection with a CuTe fallback for D0."""

    def __init__(self, vocab_size: int) -> None:
        from sglang.kernels.ops.sampling.mega_vocab_select import (
            MAX_VOCAB_BEAM_WIDTH,
        )

        self._vocab_size = int(vocab_size)
        self._single_ready = (
            mega_selection_enabled()
            and _uses_tiled_vocab_head(self._vocab_size, 1)
            and _prepare_single_kernel(self._vocab_size)
        )
        self._native_dtype = None
        self._prefill_ready = False
        if mega_selection_enabled():
            from sglang.kernels.ops.sampling._single_beam_vocab import (
                prepare_native_decode,
                prepare_vocab_prefill,
            )
            from sglang.srt.layers.logsumexp import row_logsumexp

            device = torch.device("cuda", torch.cuda.current_device())
            self._prefill_ready = prepare_vocab_prefill(device)
            width = envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get()
            dtype = (
                torch.bfloat16
                if envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get()
                else torch.float32
            )
            if (
                envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.get()
                and (width is None or 32 < width <= 256)
                and prepare_native_decode(
                    device, dtype, self._vocab_size, row_logsumexp
                )
            ):
                self._native_dtype = dtype
        # Token IDs are encoded as parent * vocab_size + token in int32.
        self._width_limit = min(MAX_VOCAB_BEAM_WIDTH, (2**31 - 1) // vocab_size)
        self._no_finish = _NoFinishFieldsCache()

    def can_select(self, group: BeamGroup) -> bool:
        if group.num_generated:
            return (
                self._single_ready or self._native_dtype is not None
            ) and 1 < group.beam_width <= min(256, self._width_limit)
        return (
            group.beam_width <= self._width_limit
            and 2 * group.beam_width <= self._vocab_size
        )

    def can_select_logits(self, logits: torch.Tensor) -> bool:
        return (
            logits.is_cuda
            and logits.ndim == 2
            and logits.shape[1] == self._vocab_size
            and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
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

    def next_step(self, group: BeamGroup) -> MegaSelectStep:
        first_step = group.num_generated == 0
        final = group.next_step_is_final()
        kv_len = (
            group.leader.kv.kv_committed_len - group.prompt_len
            if not first_step and not final
            else 0
        )
        return MegaSelectStep(depth=0 if first_step else 1, final=final, kv_len=kv_len)

    def prepare_prefill_inputs(
        self,
        leader_logits: torch.Tensor,
        leader_normalizer: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        if not self.can_select_logits(leader_logits):
            return None
        return leader_logits, leader_normalizer

    def select_prefill(self, group, logits, normalizer):
        from sglang.kernels.ops.sampling.mega_vocab_select import (
            cutedsl_select_vocab_beams,
        )

        step = self.next_step(group)
        selected = cutedsl_select_vocab_beams(
            leader_logits=logits,
            leader_normalizer=normalizer,
            leader_rows=[0],
            beam_widths=[group.beam_width],
            cum_logprobs=group.frontier_cum_logprobs,
            first_step=True,
            final=step.final,
            stop_token_ids=None if step.final else [group.stop_token_ids],
        )
        return self.group_results(step, [group], selected)

    def try_select(self, step, groups, **inputs) -> Optional[CuteVocabSelection]:
        if not self.can_select_logits(inputs["leader_logits"]):
            return None
        if step.depth:
            if inputs.get("native_decode"):
                if inputs["leader_logits"].dtype != self._native_dtype:
                    return None
            elif not self._single_ready:
                return None
        from sglang.kernels.ops.sampling._single_beam_vocab import (
            try_select_single_vocab,
        )

        return try_select_single_vocab(
            **inputs,
            first_step=step.depth == 0,
            stop_token_ids=None if step.final else [g.stop_token_ids for g in groups],
        )

    def group_results(
        self,
        step: MegaSelectStep,
        groups: Sequence[BeamGroup],
        selected: CuteVocabSelection,
    ) -> Tuple[List[MegaGroupResult], torch.Tensor]:
        results = []
        for i, group in enumerate(groups):
            beams = slice(selected.offsets[i], selected.offsets[i + 1])
            tokens = selected.tokens[beams]
            parent_idx = selected.parent_idx[beams]
            scores = selected.cum_logprobs[beams]
            if step.final:
                selection = FinalSelect(
                    tokens=tokens, parent_idx=parent_idx, cum_logprobs=scores
                )
            elif selected.num_survivors is not None:
                c2w = slice(
                    selected.cand_2w_offsets[i], selected.cand_2w_offsets[i + 1]
                )
                selection = SelectResult(
                    next_tokens=tokens,
                    parent_idx=parent_idx,
                    new_cum_logprobs=scores,
                    num_survivors=selected.num_survivors[i],
                    fin_tokens=selected.fin_tokens[c2w],
                    fin_parent_idx=selected.fin_parent_idx[c2w],
                    fin_cum_logprobs=selected.fin_cum_logprobs[c2w],
                    num_finished=selected.num_finished[i],
                )
            else:
                selection = self._no_finish.build(
                    tokens=tokens,
                    parent_idx=parent_idx,
                    cum_logprobs=scores,
                    beam_width=group.beam_width,
                    fin_capacity=2 * group.beam_width,
                )
            results.append(
                MegaGroupResult(
                    selection=selection,
                    prefix_codes=None,
                    orphans=_group_orphans(
                        selected.old_kv,
                        selected.new_kv,
                        selected.row_offsets,
                        beams,
                        i,
                    ),
                )
            )
        return results, selected.tokens


def launch_mega_segments(entries_by_step, select):
    """Yield successful launches, keeping row IDs relative to the full K1 output.

    A pre-launch rejection (for example an insufficient resident grid) leaves
    KV untouched. Retry only that range at a smaller size. A singleton that
    still declines goes through the ordinary per-request fallback.
    """
    if not entries_by_step:
        return
    from sglang.kernels.ops.sampling._single_beam import MAX_GROUPS

    for step, entries in entries_by_step.items():
        start = 0
        limit = MAX_GROUPS
        while start < len(entries):
            segment = entries[start : start + limit]
            output = select(step, segment)
            if output is not None:
                yield step, segment, output
            elif len(segment) > 1:
                limit = len(segment) // 2
                continue
            elif limit == 1:
                # An isolated unsupported request should not serialize its peers.
                limit = MAX_GROUPS
            start += len(segment)


def try_mega_prefill(selector, leaders, capture: BeamLogitsCapture):
    """Select eligible D0 leaders before spawning members in scheduler order."""
    if (
        selector is None
        or not leaders
        or capture.leader_normalizer is not None
        or capture.leader_logits.dtype != torch.float32
        or not capture.leader_logits.is_cuda
    ):
        return {}
    entries_by_step = {}
    for req, pos in leaders:
        group = req.beam_group
        if selector.can_fuse_prefill(group):
            entries_by_step.setdefault(selector.next_step(group), []).append(
                (group, pos)
            )

    def select(step, entries):
        groups = [group for group, _ in entries]
        out = selector.try_select(
            step,
            groups,
            leader_logits=capture.leader_logits,
            leader_rows=[pos for _, pos in entries],
            beam_widths=[g.beam_width for g in groups],
            cum_logprobs=[g.frontier_cum_logprobs for g in groups],
            final=step.final,
        )
        if out is not None:
            return selector.group_results(step, groups, out)[0]
        return None

    selected = {}
    for _, entries, results in launch_mega_segments(entries_by_step, select):
        for (_, pos), result in zip(entries, results, strict=True):
            selected[pos] = result
    return selected


def try_mega_decode(
    selector: Union[MegaBeamSelector, MegaVocabBeamSelector],
    step: MegaSelectStep,
    groups: Sequence[BeamGroup],
    capture: BeamLogitsCapture,
    leader_rows: Sequence[int],
    tail_starts: Sequence[int],
    req_to_token: torch.Tensor,
    *,
    native_decode: bool,
) -> Optional[Tuple[List[MegaGroupResult], torch.Tensor]]:
    """Consume the model's K1 views in place. A declined launch leaves KV untouched."""
    from sglang.kernels.ops.sampling._single_beam import num_tiles

    n = capture.leader_logits.shape[0]
    stats = capture.projection_tile_stats
    if native_decode:
        if not isinstance(selector, MegaVocabBeamSelector):
            return None
        projection = dict(native_decode=True)
    else:
        # Never calibrate an unexpected specialization on the launch stream.
        if (
            selector._vocab_size is None
            or stats is None
            or stats.ndim != 2
            or stats.shape[1] != num_tiles(selector._vocab_size)
        ):
            return None
        projection = dict(leader_tile_stats=stats[:n], tail_tile_stats=stats[n:])
    remaps = step.kv_len > 0 and not step.final
    selected = selector.try_select(
        step,
        groups,
        leader_logits=capture.leader_logits,
        **projection,
        leader_rows=leader_rows,
        tail_logits=capture.tail_logits,
        tail_starts=tail_starts,
        beam_widths=[g.beam_width for g in groups],
        cum_logprobs=[g.frontier_cum_logprobs for g in groups],
        final=step.final,
        req_to_token=req_to_token if remaps else None,
        kv_rows=[g.all_rows for g in groups] if remaps else None,
        kv_starts=[g.prompt_len for g in groups] if remaps else None,
        kv_len=step.kv_len,
    )
    if selected is None:
        return None
    return selector.group_results(step, groups, selected)
