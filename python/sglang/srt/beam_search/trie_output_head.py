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
from sglang.srt.beam_search.mega_selection import (
    defer_mega_merge,
    mega_selection_enabled,
)
from sglang.srt.beam_search.trie_config import (
    TrieOutputHeadConfig,
    get_beam_trie_config,
)
from sglang.srt.utils import is_cpu, is_npu
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

_DEFAULT_NORMALIZER_CHUNK_SIZE = 8192
logger = logging.getLogger(__name__)


class BeamTrieHeadOutput(msgspec.Struct, frozen=True):
    logits: torch.Tensor
    normalizer: Optional[torch.Tensor]
    vocab_logits: Optional[torch.Tensor] = None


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
    if enabled and mega_selection_enabled():
        # Graph capture can precede construction of the scheduler's selector.
        from sglang.srt.beam_search.mega_selection import _prepare_trie_reduction

        _prepare_trie_reduction(
            model_config.vocab_size,
            trie_codebook_size=config.codebook_size,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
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
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Logits and full-vocabulary normalizer or deferred BF16 projection.
    Dense rows keep LM-head rounding like the compact head, so they bypass the
    logits buffer."""
    head_output = compute_beam_trie_logits(
        processor, hidden_states, lm_head, logits_metadata
    )
    if head_output is None:
        logits = processor._get_logits(
            hidden_states, lm_head, logits_metadata, use_logits_buffer=False
        )
        return logits, None, None
    return head_output.logits, head_output.normalizer, head_output.vocab_logits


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
        from sglang.kernels.ops.gemm.trie_head_projection import (
            fused_trie_head_project,
            fused_trie_head_projection_supported,
        )
        from sglang.kernels.ops.sampling._single_trie_norm import trie_norm_ready

        if trie_norm_ready(
            hidden_states.device, output_head.vocab_size
        ) and fused_trie_head_projection_supported(
            hidden_states, lm_head.weight, depths, output_head.vocab_size
        ):
            try:
                logits, vocab_logits = fused_trie_head_project(
                    hidden_states,
                    lm_head.weight,
                    depths,
                    vocab_size=output_head.vocab_size,
                    token_start=output_head.config.token_start,
                    codebook_size=output_head.config.codebook_size,
                    num_codebooks=output_head.config.num_codebooks,
                    logit_scale=processor.logit_scale,
                    defer_merge=True,
                    retain_logits=True,
                    # Reuse the graph runner's shared dense output across
                    # captured shapes. K2 consumes it before the next forward.
                    logits_buffer=processor._borrow_logits_buffer_storage(
                        hidden_states, lm_head, logits_metadata.next_token_logits_buffer
                    ),
                )
            except torch.cuda.OutOfMemoryError:
                # The original chunked head has a smaller peak working set.
                pass
            else:
                return BeamTrieHeadOutput(
                    logits, normalizer=None, vocab_logits=vocab_logits
                )

    def project(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _project_lm_head(processor, hidden, weight)

    def transform(logits: torch.Tensor) -> torch.Tensor:
        return _transform_logits(processor, logits)

    head_output = output_head.project_mixed(
        hidden_states,
        lm_head.weight,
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
    # cuBLAS can round partial sums to BF16 for a vocabulary chunk but not
    # the active codebook. Use a single FP32 reduction for both, so changing
    # the projection width cannot change the parent scores through split-K.
    if hidden_states.ndim == 2 and Sm120Bf16Linear.supports(hidden_states, weight):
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

        chunks = weight[: self.vocab_size].split(self.chunk_size)
        return _normalize_chunks(
            transform(project(hidden_states, chunk)) for chunk in chunks
        )


def normalize_trie_logits(vocab_logits: torch.Tensor) -> torch.Tensor:
    """Finish normalization if the cooperative selector declined a fused head."""
    return _normalize_chunks(vocab_logits.split(_DEFAULT_NORMALIZER_CHUNK_SIZE, dim=1))


def _normalize_chunks(chunks) -> torch.Tensor:
    row_max = None
    row_log_sum = None
    for chunk_logits in chunks:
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
