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
"""Compact SID projection with streamed full-vocabulary normalization."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional

import msgspec
import torch

from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
from sglang.kernels.ops.gemm.sm120_bf16 import Sm120Bf16Linear, linear_bf16_quack
from sglang.srt.beam_search.beam_group import BeamGroupState
from sglang.srt.beam_search.mega_selection import (
    defer_mega_merge,
    mega_selection_enabled,
)
from sglang.srt.beam_search.trie_config import (
    TrieOutputHeadConfig,
    get_beam_trie_config,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.utils import is_cpu, is_npu
from sglang.srt.utils.device import async_h2d, get_cuda_version

if TYPE_CHECKING:
    from sglang.kernels.ops.sampling.beam.d1_pruning.plans import D1ProjectionPlans
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

_DEFAULT_NORMALIZER_CHUNK_SIZE = 8192
logger = logging.getLogger(__name__)


class DeferredTrieProjection(msgspec.Struct, frozen=True):
    """Borrowed model output until the worker has the live group and its priors.

    The same captured model graph can replay D1, D2 or several padded groups.
    Never infer a request's depth or width from that graph's physical row count.
    """

    hidden: torch.Tensor
    weight: torch.Tensor
    depths: torch.Tensor
    token_start: int
    processor: LogitsProcessor
    plans: D1ProjectionPlans | None = None

    @classmethod
    def maybe_defer(cls, hidden, weight, depths, processor):
        from sglang.kernels.ops.sampling.beam.d1_pruning.graph import (
            BATCHED_MAJORS,
            supports_conditional_graphs,
            supports_d1_projection,
        )

        # Model capture mode covers warmup as well as CUDA stream capture.
        # An eager forward has no runner-owned plans. Run full K1 inline.
        if not envs.SGLANG_ENABLE_BEAM_DECODE_GRAPH.get() or not get_is_capture_mode():
            return None

        head = processor.beam_trie_output_head
        config = head.config
        fixed = envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get()
        rows = len(hidden)
        # A bucket that cannot be a single request needs batched projection.
        # On SM120 keep full K1 inside the captured model graph in this case.
        if rows > 2048 or fixed not in (None, rows):
            if torch.cuda.get_device_capability(hidden.device)[0] not in BATCHED_MAJORS:
                return None
        if (
            processor.logit_scale not in (None, 1.0)
            or get_cuda_version() < (12, 8)
            or not supports_conditional_graphs()
            or not supports_d1_projection(
                fixed or min(rows, 2048),
                hidden.shape[1],
                head.vocab_size,
                config.token_start,
                config.codebook_size,
            )
        ):
            return None
        return cls(
            hidden,
            weight[: head.vocab_size],
            depths,
            config.token_start,
            processor,
        )

    def full(self):
        """Keep the physical row layout, including padding, for the original K1."""
        return _fused_projection(self.processor, self.hidden, self.weight, self.depths)

    def _try_prune(self, batch: ScheduleBatch | None, weight_epoch: int):
        """Match live groups to the exact, unpadded leader/tail projection."""
        tail = batch.beam_tail if batch is not None else None
        if (
            self.plans is None
            or not self.plans.graphs
            or tail is None
            or not tail.entries
            or len(tail.entries) != tail.num_base_rows
            or len(batch.seq_lens) != len(self.hidden)
        ):
            return None

        widths, depths, prefixes, priors = [], [], [], []
        start = 0
        for i, entry in enumerate(tail.entries):
            group = entry.group
            width, depth = group.beam_width, group.num_generated
            if (
                entry.leader_idx != i
                or entry.start != start
                or entry.end != start + width - 1
                or group.retired
                or group.state != BeamGroupState.DECODING
                or depth not in (1, 2)
                or group.next_step_is_final() != (depth == 2)
            ):
                return None
            if depth == 1:
                if group.leader.kv.kv_committed_len - group.prompt_len != 1:
                    return None
                prefixes.append(group.trie_prefix_codes)
                priors.append(group.frontier_cum_logprobs)
            start = entry.end
            widths.append(width)
            depths.append(depth)
        if not prefixes or tail.num_base_rows + start != len(self.hidden):
            return None

        return self.plans.project(
            self.hidden,
            self.weight,
            self.token_start,
            tuple(widths),
            tuple(depths),
            prefixes,
            priors,
            weight_epoch,
        )

    def resolve(self, output, batch: ScheduleBatch | None, weight_epoch: int):
        projected = self._try_prune(batch, weight_epoch)
        if projected is not None:
            output.next_token_logits, output.beam_tile_stats = projected
            return

        # Decode graphs can be padded. Complete K1 before trimming the views.
        full = self.full()
        output.beam_projection = None
        n = len(batch.seq_lens) if batch is not None else len(self.hidden)
        output.next_token_logits = full.logits[:n]
        if full.tile_stats is not None:
            output.beam_tile_stats = full.tile_stats[:n]
        else:
            output.beam_normalizer = full.normalizer[:n]


class BeamTrieHeadOutput(msgspec.Struct, frozen=True):
    logits: Optional[torch.Tensor]
    normalizer: Optional[torch.Tensor]
    tile_stats: Optional[torch.Tensor] = None
    projection: Optional[DeferredTrieProjection] = None


def configure_model_trie_output_heads(
    model: torch.nn.Module,
    model_config: ModelConfig,
    device: str,
    *,
    lora_enabled: bool,
) -> bool:
    """Install the compact head on the model's LogitsProcessors when the setup
    allows it; returns whether it is on."""
    config = get_beam_trie_config(model_config)
    if config is None:
        return False
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.runtime_context import get_exec, get_parallel

    reason = None
    if device != "cuda":
        reason = "device is not CUDA"
    elif get_parallel().tp_size != 1:
        reason = "TP size is not 1"
    elif model_config.quantization is not None:
        reason = "the LM head is quantized"
    elif lora_enabled:
        reason = "LoRA is enabled"
    elif get_exec().deterministic.rl_on_policy_target is not None:
        reason = "an RL on-policy target is set"
    elif get_exec().overlap.enable_two_batch_overlap:
        reason = "two-batch overlap is enabled"
    enabled = reason is None
    configured = 0
    for module in model.modules():
        if isinstance(module, LogitsProcessor):
            module.beam_trie_output_head = (
                BeamTrieOutputHead(config, module.vocab_size) if enabled else None
            )
            configured += 1
    if enabled and configured == 0:
        raise RuntimeError(
            "A model-bundled beam trie was discovered, but the loaded "
            "generation model has no compatible LogitsProcessor"
        )
    if enabled:
        logger.info("Beam trie: compact SID output head on")
    else:
        logger.info(
            "Beam trie: compact SID output head off (%s); dense LM head", reason
        )
    return enabled


def beam_trie_logits(
    processor: LogitsProcessor,
    hidden_states: torch.Tensor,
    lm_head: VocabParallelEmbedding,
    logits_metadata: LogitsMetadata,
) -> BeamTrieHeadOutput:
    """Logits and full-vocabulary normalizer or deferred online LSE statistics.
    Dense rows keep LM-head rounding like the compact head, so they bypass the
    logits buffer."""
    head_output = compute_beam_trie_logits(
        processor, hidden_states, lm_head, logits_metadata
    )
    if head_output is None:
        logits = processor._get_logits(
            hidden_states, lm_head, logits_metadata, use_logits_buffer=False
        )
        return BeamTrieHeadOutput(logits, None)
    return head_output


def compute_beam_trie_logits(
    processor: LogitsProcessor,
    hidden_states: torch.Tensor,
    lm_head: VocabParallelEmbedding,
    logits_metadata: LogitsMetadata,
) -> Optional[BeamTrieHeadOutput]:
    """Compact SID logits for trie decode rows; None runs the dense path."""
    from sglang.srt.layers.logits_processor import (
        LogitsProcessor,
        should_apply_lm_head_quant_method,
    )
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    output_head = processor.beam_trie_output_head
    depths = logits_metadata.beam_trie_levels
    if (
        output_head is None
        or depths is None
        or not isinstance(lm_head, VocabParallelEmbedding)
        or should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)
    ):
        return None
    if depths.ndim != 1 or depths.shape[0] != hidden_states.shape[0]:
        raise RuntimeError("Per-row beam trie depths must match the LM-head input rows")
    assert not processor.do_tensor_parallel_all_gather

    use_mega = mega_selection_enabled() and hidden_states.is_cuda
    if use_mega and (
        type(processor) is not LogitsProcessor
        or processor.use_fp32_lm_head_output
        or (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
    ):
        # Only the model's dense path can apply custom transforms and output dtypes.
        return None
    if (
        use_mega
        and not processor.use_fp32_lm_head
        and processor.final_logit_softcapping is None
        and output_head.chunk_size == _DEFAULT_NORMALIZER_CHUNK_SIZE
        and defer_mega_merge(
            hidden_states,
            logits_metadata,
            vocab_size=output_head.vocab_size,
            trie_codebook_size=output_head.config.codebook_size,
        )
    ):
        from sglang.kernels.ops.gemm.beam.trie_head_projection import (
            fused_trie_head_projection_supported,
        )

        if fused_trie_head_projection_supported(
            hidden_states, lm_head.weight, depths, output_head.vocab_size
        ):
            if envs.SGLANG_ENABLE_BEAM_D1_PRUNING.get():
                projection = DeferredTrieProjection.maybe_defer(
                    hidden_states, lm_head.weight, depths, processor
                )
                if projection is not None:
                    return BeamTrieHeadOutput(None, None, projection=projection)
            return _fused_projection(processor, hidden_states, lm_head.weight, depths)

    return _chunked_projection(processor, hidden_states, lm_head.weight, depths)


def _fused_projection(
    processor: LogitsProcessor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    depths: torch.Tensor,
) -> BeamTrieHeadOutput:
    """Run full K1 for immediate and deferred projections, including padded rows."""
    from sglang.kernels.ops.gemm.beam.trie_head_projection import (
        fused_trie_head_project,
    )

    head = processor.beam_trie_output_head
    config = head.config
    try:
        logits, stats = fused_trie_head_project(
            hidden_states,
            weight,
            depths,
            vocab_size=head.vocab_size,
            token_start=config.token_start,
            codebook_size=config.codebook_size,
            num_codebooks=config.num_codebooks,
            logit_scale=processor.logit_scale,
            defer_merge=True,
        )
    except torch.cuda.OutOfMemoryError:
        # Leave the exception scope before allocating the smaller chunks.
        pass
    else:
        return BeamTrieHeadOutput(logits, None, tile_stats=stats)
    return _chunked_projection(processor, hidden_states, weight, depths)


def _chunked_projection(
    processor: LogitsProcessor,
    hidden_states: torch.Tensor,
    matrix: torch.Tensor,
    depths: torch.Tensor,
) -> BeamTrieHeadOutput:
    def project(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _project_lm_head(processor, hidden, weight)

    def transform(logits: torch.Tensor) -> torch.Tensor:
        return _transform_logits(processor, logits)

    head_output = processor.beam_trie_output_head.project_mixed(
        hidden_states,
        matrix,
        depths,
        project,
        transform,
        use_grouped_projection=not processor.use_fp32_lm_head,
    )
    # Match the dense path: logit_scale runs in the LM-head dtype, then
    # scoring and softcapping consume FP32 logits.
    logits = transform(head_output.logits).float()
    return BeamTrieHeadOutput(logits=logits, normalizer=head_output.normalizer)


def _project_lm_head(
    processor: LogitsProcessor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    if processor.use_fp32_lm_head:
        use_mm_out_dtype = (
            hidden_states.is_cuda
            and hidden_states.dtype == weight.dtype
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
        )
        if use_mm_out_dtype:
            return torch.mm(hidden_states, weight.T, out_dtype=torch.float32)
        return torch.matmul(hidden_states.to(torch.float32), weight.to(torch.float32).T)
    # Match Mega's FP32 accumulation on SM120 even on the chunked fallback.
    # cuBLAS split-K can round partial sums to BF16 and reorder beam parents.
    if (
        mega_selection_enabled()
        and hidden_states.ndim == 2
        and Sm120Bf16Linear.supports(hidden_states, weight)
    ):
        return linear_bf16_quack(hidden_states, weight, tuned=False)
    return torch.matmul(hidden_states.to(weight.dtype), weight.T)


def _transform_logits(processor: LogitsProcessor, logits: torch.Tensor) -> torch.Tensor:
    if processor.logit_scale is not None and processor.logit_scale != 1.0:
        logits.mul_(processor.logit_scale)
    softcap = processor.final_logit_softcapping
    if softcap is None:
        return logits
    logits = logits.float()
    if not (is_npu() or is_cpu()):
        softcap_inplace_logits(logits, softcap)
    else:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def build_trie_row_levels(
    batch: ScheduleBatch, model_runner: ModelRunner
) -> Optional[torch.Tensor]:
    """Per-row SID codebook depths of an all-beam decode batch on the compact
    head; None runs the dense LM head."""
    if (
        batch.forward_mode.is_decode()
        and batch.beam_tail is not None
        and model_runner.beam_trie_compact_enabled
        and batch.reqs
        and all(req.beam_group is not None for req in batch.reqs)
    ):
        beam_trie_config = get_beam_trie_config(model_runner.model_config)
        assert beam_trie_config is not None
        max_level = beam_trie_config.num_codebooks - 1
        row_levels = [
            min(req.beam_group.num_generated, max_level) for req in batch.reqs
        ]
        for entry in batch.beam_tail.entries:
            level = min(entry.group.num_generated, max_level)
            row_levels.extend([level] * (entry.end - entry.start))
        assert len(row_levels) == len(batch.seq_lens)
        return async_h2d(row_levels, dtype=torch.int64, device=batch.device)
    return None


class BeamTrieOutputHead:
    """Projects the active SID codebook and optional full-vocabulary scores."""

    def __init__(
        self,
        config: TrieOutputHeadConfig,
        vocab_size: int,
        chunk_size: int = _DEFAULT_NORMALIZER_CHUNK_SIZE,
    ):
        self.config = config
        self.vocab_size = vocab_size
        self.chunk_size = chunk_size

    def project_mixed(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        depths: torch.Tensor,
        project: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        transform: Callable[[torch.Tensor], torch.Tensor],
        use_grouped_projection: bool = False,
    ) -> BeamTrieHeadOutput:
        start = self.config.token_start
        end = self.config.token_end
        logits = None
        if use_grouped_projection:
            from sglang.kernels.ops.gemm.codebook_projection import (
                project_active_codebook_logits,
            )

            logits = project_active_codebook_logits(
                hidden_states,
                weight[start:end],
                depths,
                self.config.codebook_size,
            )
        if logits is None:
            all_logits = project(hidden_states, weight[start:end]).view(
                hidden_states.shape[0],
                self.config.num_codebooks,
                self.config.codebook_size,
            )
            row_indices = torch.arange(
                hidden_states.shape[0], device=hidden_states.device
            )
            logits = all_logits[row_indices, depths]
        normalizer = self._stream_normalizer(hidden_states, weight, project, transform)
        return BeamTrieHeadOutput(logits, normalizer)

    def _stream_normalizer(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        project: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        transform: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if self.vocab_size > weight.shape[0]:
            raise RuntimeError(
                f"Model vocabulary ({self.vocab_size}) exceeds LM-head rows "
                f"({weight.shape[0]})"
            )

        row_max = None
        row_log_sum = None
        for start in range(0, self.vocab_size, self.chunk_size):
            logical_end = min(start + self.chunk_size, self.vocab_size)
            chunk_logits = project(hidden_states, weight[start:logical_end])
            chunk_logits = transform(chunk_logits)
            if chunk_logits.is_cuda:
                from sglang.srt.layers.logsumexp import row_logsumexp

                chunk_max, chunk_log_sum = row_logsumexp(chunk_logits)
            else:
                chunk_logits = chunk_logits.float()
                chunk_max = chunk_logits.max(dim=-1).values
                chunk_log_sum = torch.log(
                    torch.exp(chunk_logits - chunk_max[:, None]).sum(dim=-1)
                )

            if row_max is None:
                row_max = chunk_max
                row_log_sum = chunk_log_sum
            else:
                next_max = torch.maximum(row_max, chunk_max)
                row_log_sum = torch.logaddexp(
                    row_log_sum + row_max - next_max,
                    chunk_log_sum + chunk_max - next_max,
                )
                row_max = next_max

        assert row_max is not None and row_log_sum is not None
        return torch.stack((row_max, row_log_sum), dim=1)
