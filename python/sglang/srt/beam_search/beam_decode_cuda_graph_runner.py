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
"""CUDA graphs for decode batches made only of beam requests.

Next to each ordinary decode graph, a beam graph reads the compact trie head and
shared-context attention inputs from fixed buffers; replay copies the batch's
inputs into them.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.beam_search import shared_context_attention
from sglang.srt.beam_search.forward_inputs import (
    BeamForwardInputs,
    asks_logits_in_lm_head_dtype,
)
from sglang.srt.beam_search.shared_context_attention import (
    BeamAttentionBucket,
    BeamAttentionMetadata,
)
from sglang.srt.beam_search.trie_config import compact_d2_enabled, get_beam_trie_config
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_logits_variant,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.beam_search.shared_context_attention_variable_width import (
        VariableWidthSharedContextInput,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

# Takes the LoRA label's place in the graph key; a server with LoRA captures no
# beam graph.
BEAM_GRAPH_VARIANT = "beam"


class TrieLevelsInput:
    """Graph buffer for the trie levels, which the compact trie head reads."""

    def __init__(self, *, max_rows: int, device):
        self._graph_levels = torch.zeros(max_rows, dtype=torch.int64, device=device)

    def can_capture(self, graph_size: int) -> bool:
        return True

    def prepare_capture_inputs(self, graph_size: int) -> torch.Tensor:
        return self._graph_levels[:graph_size]

    def can_replay(
        self, trie_levels: Optional[torch.Tensor], *, graph_size: int
    ) -> bool:
        return trie_levels is not None

    def load_replay_inputs(self, trie_levels: torch.Tensor) -> None:
        # Padding rows keep an earlier batch's levels; a stale level is a valid depth.
        self._graph_levels[: trie_levels.shape[0]].copy_(trie_levels)


class _BucketBuffers:
    """One pair of stable buffers per width, reused across captured sizes.

    The first four fields share a single torch.cat. Their offsets vary with the
    group count, so every capture initializes its own views before recording.
    """

    def __init__(
        self,
        width: int,
        max_groups: int,
        max_context_len: int,
        max_decode_len: int,
        device,
    ):
        self.width = width
        self.max_context_len = max_context_len
        self.max_decode_len = max_decode_len
        int32 = {"dtype": torch.int32, "device": device}
        self._packed_buffer = torch.zeros(sum(self._packed_sizes(max_groups)), **int32)
        self._decode_slots_buffer = torch.zeros(
            (max_groups, width * max_decode_len), **int32
        )

    def _packed_sizes(self, num_groups: int) -> tuple[int, int, int, int]:
        """Element counts of row_indices, context_cu_seqlens, decode_lens and
        context_slots, in buffer order."""
        return (
            num_groups * self.width,
            num_groups + 1,
            num_groups,
            num_groups * self.max_context_len,
        )

    def prepare_bucket(self, num_groups: int, row_offset: int) -> BeamAttentionBucket:
        sizes = self._packed_sizes(num_groups)
        packed = self._packed_buffer[: sum(sizes)]
        row_indices, context_cu_seqlens, decode_lens, context_slots = packed.split(
            sizes
        )
        bucket = BeamAttentionBucket(
            row_indices=row_indices.view(num_groups, self.width),
            context_slots=context_slots,
            context_cu_seqlens=context_cu_seqlens,
            decode_slots=self._decode_slots_buffer[:num_groups],
            beam_width=self.width,
            decode_lens=decode_lens,
        )

        rows = torch.arange(num_groups * self.width, device=self._packed_buffer.device)
        bucket.context_cu_seqlens.copy_(rows[: num_groups + 1])
        if row_offset:
            rows.add_(row_offset)
        bucket.row_indices.copy_(rows.view_as(bucket.row_indices))
        bucket.decode_lens.fill_(self.max_decode_len)
        bucket.context_slots.zero_()
        bucket.decode_slots.zero_()
        return bucket

    def can_load_bucket(self, bucket: BeamAttentionBucket, groups: int) -> bool:
        # The first three packed fields have fixed offsets in the captured graph.
        # Only the slot arrays may be shorter than their reserved capacity.
        width = self.width
        return (
            bucket.beam_width == width
            and bucket.row_indices.shape == (groups, width)
            and bucket.context_cu_seqlens.shape == (groups + 1,)
            and bucket.decode_lens.shape == (groups,)
            and bucket.context_slots.ndim == 1
            and bucket.context_slots.numel() <= groups * self.max_context_len
            and bucket.decode_slots.ndim == 2
            and bucket.decode_slots.shape[0] == groups
            and bucket.decode_slots.shape[1] <= width * self.max_decode_len
        )

    def load_bucket(self, batch_bucket: BeamAttentionBucket) -> None:
        # The kernel only reads up to the current lengths.
        # The order of _packed_sizes.
        packed = (
            batch_bucket.row_indices.reshape(-1),
            batch_bucket.context_cu_seqlens,
            batch_bucket.decode_lens,
            batch_bucket.context_slots,
        )
        packed_len = sum(tensor.numel() for tensor in packed)
        torch.cat(packed, out=self._packed_buffer[:packed_len])
        num_groups, decode_width = batch_bucket.decode_slots.shape
        self._decode_slots_buffer[:num_groups, :decode_width].copy_(
            batch_bucket.decode_slots
        )


# A graph key has room for just one layout per row count. Each pair gives
# the beam width and number of whole groups in one attention launch.
_Layout = tuple[tuple[int, int], ...]


def _capture_layouts(
    sizes: list[int], widths: tuple[int, ...], preferred_width: Optional[int]
) -> dict[int, _Layout]:
    if len(widths) == 1:
        width = widths[0]
        return {n: ((width, n // width),) for n in sizes if n % width == 0}

    # Add widths in order so permutations count only once. None marks an
    # ambiguous sum. Extending it cannot make the partition unique again.
    plans: dict[int, Optional[_Layout]] = {0: ()}
    max_size = max(sizes)
    for width in widths:
        for n in range(width, max_size + 1):
            if n - width not in plans:
                continue
            prefix = plans[n - width]
            if n in plans or prefix is None:
                plans[n] = None
            elif prefix and prefix[-1][0] == width:
                plans[n] = prefix[:-1] + ((width, prefix[-1][1] + 1),)
            else:
                plans[n] = prefix + ((width, 1),)

    # Apply the automatic D3 preference only after resolving all sums.
    # Preferring a full-width graph must not make a larger layout unique.
    result = {}
    for n in sizes:
        if preferred_width and n % preferred_width == 0:
            result[n] = ((preferred_width, n // preferred_width),)
        elif plan := plans.get(n):
            result[n] = plan
    return result


class FixedWidthSharedContextInput:
    """One bucket per width for the default and split-KV attention kernels.

    Each graph replays only the whole groups in its captured layout. The
    variable-width kernels have their own packed layout and allow padding.
    """

    def __init__(
        self,
        *,
        capture_sizes: list[int],
        device,
        widths: tuple[int, ...],
        max_context_len: int,
        max_decode_len: int,
        preferred_width: Optional[int] = None,
    ):
        self.widths = tuple(sorted(set(widths)))
        if not self.widths or self.widths[0] < 2:
            raise ValueError(f"Beam graph widths must be at least 2, got {widths}.")
        self._layouts = _capture_layouts(capture_sizes, self.widths, preferred_width)
        # Ordinary decode buckets can dwarf the largest usable beam graph.
        capacity = {}
        for layout in self._layouts.values():
            for width, groups in layout:
                capacity[width] = max(capacity.get(width, 0), groups)
        self._per_width = {
            width: _BucketBuffers(
                width, groups, max_context_len, max_decode_len, device
            )
            for width, groups in capacity.items()
        }

    def can_capture(self, graph_size: int) -> bool:
        return graph_size in self._layouts

    def prepare_capture_inputs(self, graph_size: int) -> BeamAttentionMetadata:
        spec = self._layouts[graph_size]
        buckets = []
        row_cursor = 0
        for width, num_groups in spec:
            buckets.append(
                self._per_width[width].prepare_bucket(num_groups, row_cursor)
            )
            row_cursor += width * num_groups
        return BeamAttentionMetadata(buckets=buckets, num_rows=graph_size)

    def can_replay(
        self, metadata: Optional[BeamAttentionMetadata], *, graph_size: int
    ) -> bool:
        if metadata is None or metadata.num_rows != graph_size:
            return False
        spec = self._layouts.get(graph_size)
        if spec is None or len(metadata.buckets) != len(spec):
            return False
        if len(spec) == 1:
            width, groups = spec[0]
            return self._per_width[width].can_load_bucket(metadata.buckets[0], groups)
        by_width = {b.beam_width: b for b in metadata.buckets}
        for width, num_groups in spec:
            bucket = by_width.get(width)
            if bucket is None or not self._per_width[width].can_load_bucket(
                bucket, num_groups
            ):
                return False
        return True

    def load_replay_inputs(self, metadata: BeamAttentionMetadata) -> None:
        for bucket in metadata.buckets:
            self._per_width[bucket.beam_width].load_bucket(bucket)


def _fixed_width_input(
    model_runner: ModelRunner, sizes: list[int]
) -> Optional[FixedWidthSharedContextInput]:
    if model_runner.lora_manager is not None:
        logger.warning("Shared-context beam graphs are disabled with LoRA.")
        return None

    width = envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get()
    if width is not None and width < 2:
        raise ValueError("SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH must be at least 2.")
    extra = envs.SGLANG_BEAM_DECODE_GRAPH_EXTRA_WIDTHS.get()
    try:
        widths = {int(w) for w in extra or ()}
        if any(w < 2 for w in widths):
            raise ValueError
    except ValueError:
        raise ValueError(
            "SGLANG_BEAM_DECODE_GRAPH_EXTRA_WIDTHS requires comma-separated "
            f"integers of at least 2, got {extra!r}."
        ) from None

    config = model_runner.model_config
    trie = get_beam_trie_config(config)
    preferred_width = None
    if width is not None:
        widths.add(width)
        if extra is None and trie is not None and compact_d2_enabled():
            roots = trie.read_root_count()
            if 1 < roots < width:
                widths.add(roots)
                preferred_width = width
                if roots not in sizes:
                    logger.warning(
                        "Single-request compact D2 will run eagerly. Include "
                        "%d rows in --cuda-graph-bs-decode for the trie roots "
                        "and keep %d rows for full-width decode.",
                        roots,
                        width,
                    )
    if not widths:
        logger.warning(
            "Set SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH to enable "
            "shared-context beam graphs. Running eagerly."
        )
        return None

    capacity = (
        trie.num_codebooks
        if trie
        else envs.SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY.get()
    )
    if capacity is None:
        logger.warning(
            "Without a trie, set SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY "
            "to enable shared-context beam graphs. Running eagerly."
        )
        return None
    if capacity < 2:
        raise ValueError(
            "SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY must be at least 2."
        )
    # The step that generates token n attends the n - 1 earlier tokens.
    return FixedWidthSharedContextInput(
        device=model_runner.device,
        widths=tuple(widths),
        max_context_len=config.context_len,
        max_decode_len=capacity - 1,
        capture_sizes=sizes,
        preferred_width=preferred_width,
    )


class BeamGraphInputs:
    """What the beam graphs are captured with: one buffer per BeamForwardInputs
    tensor field, None when no graph reads its field, and whether the graphs
    return their logits in the LM head's dtype."""

    def __init__(
        self,
        *,
        trie_levels_input: Optional[TrieLevelsInput],
        shared_context_input: Optional[
            FixedWidthSharedContextInput | VariableWidthSharedContextInput
        ],
        logits_in_lm_head_dtype: bool,
    ):
        self.trie_levels_input = trie_levels_input
        self.shared_context_input = shared_context_input
        self._logits_in_lm_head_dtype = logits_in_lm_head_dtype

    def _inputs_with_batch_values(self, beam: BeamForwardInputs):
        return (
            (self.trie_levels_input, beam.trie_levels),
            (self.shared_context_input, beam.attention_metadata),
        )

    def can_capture(self, graph_size: int) -> bool:
        graph_inputs = (self.trie_levels_input, self.shared_context_input)
        return all(
            graph_input.can_capture(graph_size)
            for graph_input in graph_inputs
            if graph_input is not None
        )

    def prepare_capture_inputs(self, graph_size: int) -> BeamForwardInputs:
        return BeamForwardInputs(
            trie_levels=(
                None
                if self.trie_levels_input is None
                else self.trie_levels_input.prepare_capture_inputs(graph_size)
            ),
            attention_metadata=(
                None
                if self.shared_context_input is None
                else self.shared_context_input.prepare_capture_inputs(graph_size)
            ),
            logits_in_lm_head_dtype=self._logits_in_lm_head_dtype,
        )

    def can_replay(self, beam: BeamForwardInputs, *, graph_size: int) -> bool:
        for graph_input, batch_value in self._inputs_with_batch_values(beam):
            if graph_input is None:
                # The batch runs a fast path the graphs do not hold.
                if batch_value is not None:
                    return False
            elif not graph_input.can_replay(batch_value, graph_size=graph_size):
                return False
        return True

    def load_replay_inputs(self, beam: BeamForwardInputs) -> None:
        for graph_input, batch_value in self._inputs_with_batch_values(beam):
            if graph_input is not None:
                graph_input.load_replay_inputs(batch_value)

    @classmethod
    def create(
        cls, model_runner: ModelRunner, capture_sizes: list[int]
    ) -> Optional[BeamGraphInputs]:
        max_rows = max(capture_sizes)
        shared_context_input = None
        if shared_context_attention.enabled() and (
            shared_context_attention.supports_shared_context(model_runner)
        ):
            if shared_context_attention.selected_kernel().variable_width:
                from sglang.srt.beam_search import (
                    shared_context_attention_variable_width as variable_width,
                )

                shared_context_input = (
                    variable_width.VariableWidthSharedContextInput.create(
                        model_runner, max_rows=max_rows
                    )
                )
            else:
                shared_context_input = _fixed_width_input(model_runner, capture_sizes)
            if shared_context_input is None:
                # Every all-beam batch carries shared-context metadata here, so a
                # graph without that input would never replay.
                return None
        trie_levels_input = (
            TrieLevelsInput(max_rows=max_rows, device=model_runner.device)
            if model_runner.beam_trie_compact_enabled
            else None
        )
        if trie_levels_input is None and shared_context_input is None:
            logger.info(
                "No beam decode graphs captured; all-beam batches run neither the "
                "compact trie head nor shared-context attention and replay the "
                "ordinary decode graphs."
            )
            return None
        return cls(
            trie_levels_input=trie_levels_input,
            shared_context_input=shared_context_input,
            logits_in_lm_head_dtype=asks_logits_in_lm_head_dtype(
                model_runner.model_config,
                runs_shared_context_attention=shared_context_input is not None,
            ),
        )


class BeamDecodeCudaGraphRunner(DecodeCudaGraphRunner):
    """Decode graph runner that also replays decode batches of beam requests.

    The default and split-KV shared-context kernels require the exact row count
    and group layout. Variable-width attention and trie-only batches may pad to
    the next captured size. Ordinary batches use the parent's graphs.
    """

    @staticmethod
    def enabled(spec_algorithm: SpeculativeAlgorithm) -> bool:
        # BeamCoordinator.validate_and_init refuses beam requests under
        # speculative decoding, PP and DP attention. PP also breaks replay:
        # non-last ranks return no beam_normalizer.
        return (
            envs.SGLANG_ENABLE_BEAM_DECODE_GRAPH.get()
            and spec_algorithm.is_none()
            and get_parallel().pp_size == 1
            and not is_dp_attention_enabled()
        )

    def __init__(self, model_runner: ModelRunner, **kwargs):
        # Set before the parent's __init__, which captures the graphs.
        self._beam_graph_inputs = None
        self._captured_beam_sizes: set[int] = set()
        self._capturing_beam_graph = False
        super().__init__(model_runner, **kwargs)
        self._log_captured_beam_graphs()

    def capture(self) -> None:
        # The parent has now resolved the actual buckets, including alignment
        # and request-pool limits. Only allocate buffers for those sizes.
        if self._beam_graph_inputs is None:
            self._beam_graph_inputs = BeamGraphInputs.create(
                self.model_runner, self.capture_bs
            )
        super().capture()

    def _log_captured_beam_graphs(self) -> None:
        graph_inputs = self._beam_graph_inputs
        if graph_inputs is None:
            return
        if self._captured_beam_sizes:
            logger.info(
                "Beam decode graphs captured for %s rows (compact trie head %s, "
                "shared-context attention %s).",
                sorted(self._captured_beam_sizes),
                "on" if graph_inputs.trie_levels_input is not None else "off",
                "on" if graph_inputs.shared_context_input is not None else "off",
            )
        else:
            logger.warning(
                "No beam graph captured for decode buckets %s. Beam batches run "
                "eagerly. Set --cuda-graph-bs-decode to include sizes with a "
                "unique partition into the configured beam widths.",
                self.capture_bs,
            )

    def capture_one_shape(
        self, size, forward, variant_label=None, attention_variant=None
    ):
        graph_inputs = self._beam_graph_inputs
        # Every configured bucket is also an ordinary decode padding target.
        super().capture_one_shape(size, forward, variant_label, attention_variant)
        if graph_inputs is None or not graph_inputs.can_capture(size):
            return
        self._set_profile_trace_tag(
            size, BEAM_GRAPH_VARIANT, attention_variant, get_capture_logits_variant()
        )
        self._capturing_beam_graph = True
        try:
            super().capture_one_shape(
                size, forward, BEAM_GRAPH_VARIANT, attention_variant
            )
            self._captured_beam_sizes.add(size)
        finally:
            self._capturing_beam_graph = False

    def capture_prepare(self, size, num_tokens=None):
        forward_batch, attn_backend, pp_proxy_tensors = super().capture_prepare(
            size, num_tokens=num_tokens
        )
        if self._capturing_beam_graph:
            forward_batch.beam = self._beam_graph_inputs.prepare_capture_inputs(size)
        return forward_batch, attn_backend, pp_proxy_tensors

    def _resolve_lora_variant(self, forward_batch: ForwardBatch):
        if forward_batch.beam is not None:
            return BEAM_GRAPH_VARIANT
        return super()._resolve_lora_variant(forward_batch)

    def _can_run_beam_graph(self, forward_batch: ForwardBatch) -> bool:
        graph_inputs = self._beam_graph_inputs
        rows = forward_batch.batch_size
        if graph_inputs is None or rows > self.max_bs:
            return False
        # Fixed layouts require the raw row count. Variable-width attention
        # and trie levels allow padding, which the parent handles separately.
        return graph_inputs.can_replay(forward_batch.beam, graph_size=rows)

    def can_run_graph(self, forward_batch: ForwardBatch):
        if not super().can_run_graph(forward_batch):
            return False
        if self.disable_padding or self._beam_graph_inputs is None:
            return True
        # The parent only checks capacity when padding is enabled. This runner
        # excludes DP attention and speculative decoding, so load_batch uses the
        # local bucket with no verify logits variant.
        size = self._pad_to_bucket(forward_batch.batch_size, self.capture_bs)
        key = self._make_graph_key(
            size,
            self._resolve_lora_variant(forward_batch),
            self._resolve_attention_variant(forward_batch, size),
        )
        return self.backend.can_run(forward_batch, key)

    def load_batch(self, forward_batch: ForwardBatch, pp_proxy_tensors=None):
        if forward_batch.beam is not None:
            self._beam_graph_inputs.load_replay_inputs(forward_batch.beam)
        super().load_batch(forward_batch, pp_proxy_tensors)

    def _init_replay_attn_metadata(self, forward_batch: ForwardBatch, **kwargs):
        # A shared-context beam graph reads the loaded beam metadata and needs no
        # FlashInfer plan.
        if shared_context_attention.has_shared_context(forward_batch):
            return
        super()._init_replay_attn_metadata(forward_batch, **kwargs)

    def _process_output_after_replay(self, output, forward_batch: ForwardBatch):
        if output.beam_normalizer is None:
            return output
        return dataclasses.replace(
            output, beam_normalizer=output.beam_normalizer[: self.raw_num_token]
        )
