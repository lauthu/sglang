"""Runner-level admission for prompt plus independent sibling queries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


def fused_prefill_unsupported_reason(
    model_runner: ModelRunner, mode: str
) -> Optional[str]:
    """Check the loaded model once, before charging or allocating sibling rows."""
    if mode not in ("fused_prefill", "fused_prefill_pruned"):
        return None
    from sglang.srt.runtime_context import get_parallel

    config = model_runner.model_config
    if config.model_is_mrope:
        return "mRoPE requires three position axes for each sibling"
    if model_runner.device != "cuda":
        return "sibling attention requires CUDA"
    parallel = get_parallel()
    if parallel.tp_size != 1:
        return "sibling projection requires TP=1"
    if parallel.enable_prefill_cp:
        return "context parallel prefill partitions the sibling rows"
    if not model_runner.beam_trie_compact_enabled:
        return "the compact trie output head is disabled"
    if model_runner.page_size != 1:
        return "sibling KV slots require page size 1"
    # The sibling kernel reads unscaled K/V buffers directly.
    if (
        model_runner.kv_cache_dtype not in (torch.float16, torch.bfloat16)
        or model_runner.kv_cache_dtype != config.dtype
    ):
        return "KV cache and model must have matching FP16 or BF16 dtype"

    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    # Hybrid runners can use entirely different backends for prefill and decode.
    backend = model_runner.attn_backend.resolve(ForwardMode.EXTEND)
    if type(backend) is not FlashAttentionBackend:
        return "sibling prefill requires FlashAttention"
    if (
        backend.fa_skip_kv_cache
        or backend._kv_shard_pool is not None
        or backend.runner_ids.is_translating
        or backend.kv_cache_dtype != model_runner.kv_cache_dtype
    ):
        return "sibling attention requires direct, unsharded KV cache access"
    if (
        config.is_encoder_decoder
        or config.attention_arch != AttentionArch.MHA
        or backend.use_mla
        or backend.local_attn_builder is not None
        or model_runner.sliding_window_size is not None
    ):
        return "sibling attention requires causal MHA without local windows"

    from sglang.srt.beam_search.trie_output_head import supports_beam_trie_projection
    from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
    from sglang.srt.models.qwen3 import Qwen3ForCausalLM

    # Sinks, score modifiers and LSE requests can come from the model's forward
    # call and cannot be inferred by inspecting RadixAttention alone.
    model = model_runner.model
    if type(model) is not Qwen3ForCausalLM:
        return "sibling attention is currently implemented for Qwen3ForCausalLM"
    if (
        model.logits_processor.beam_trie_output_head is None
        or not supports_beam_trie_projection(model.lm_head)
    ):
        return "the active LM head cannot project compact trie rows"
    for layer in model.modules():
        if not isinstance(layer, RadixAttention):
            continue
        if (
            layer.attn_type != AttentionType.DECODER
            or layer.is_cross_attention
            or layer.sliding_window_size >= 0
            or layer.logit_cap
            or layer.k_scale is not None
            or layer.v_scale is not None
            or layer.v_head_dim != layer.head_dim
            or layer.tp_k_head_num != layer.tp_v_head_num
            or layer.tp_q_head_num % layer.tp_k_head_num
            or not layer.use_prefill_attention_wrapper
        ):
            return "attention layer is incompatible with independent sibling queries"
        # Sibling kernels read raw [slot, head, dim] buffers without FA's
        # paged view. Check the layout without triggering a KV load-back.
        view = backend.kv_layers.layer(layer.layer_id).view
        if (
            view.kv_cache_layout not in ("nhd", "page_major")
            or view.is_quantized_kv_cache
        ):
            return "sibling attention requires slot-major, unquantized KV buffers"
    return None
