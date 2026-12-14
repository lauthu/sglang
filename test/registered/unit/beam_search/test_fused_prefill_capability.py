"""Admission checks for sibling attention use the live prefill runner."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.fused_prefill_capability import (
    fused_prefill_unsupported_reason,
)
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen3 import Qwen3ForCausalLM

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _ModelConfig:
    hf_config = SimpleNamespace()
    model_path = revision = None
    vocab_size = 32
    is_draft_model = False


def _make_runner():
    model = Qwen3ForCausalLM.__new__(Qwen3ForCausalLM)
    torch.nn.Module.__init__(model)
    model.attn = RadixAttention(4, 64, 0.125, 2, layer_id=0)
    model.lm_head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(model.lm_head)
    model.lm_head.quant_method = None
    model.lm_head.weight = torch.nn.Parameter(torch.zeros(32, 2))
    model.logits_processor = SimpleNamespace(beam_trie_output_head=object())
    fa = FlashAttentionBackend.__new__(FlashAttentionBackend)
    fa.fa_skip_kv_cache = False
    fa.local_attn_builder = None
    fa.use_mla = False
    fa.kv_cache_dtype = torch.bfloat16
    fa.runner_ids = SimpleNamespace(is_translating=False)
    kv = SimpleNamespace(
        view=SimpleNamespace(kv_cache_layout="nhd", is_quantized_kv_cache=False)
    )
    fa.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(layer=lambda index: kv)
    )
    hybrid = HybridAttnBackend.__new__(HybridAttnBackend)
    hybrid.prefill_backend = fa
    hybrid.decode_backend = SimpleNamespace(resolve=lambda mode: object())
    return SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(
            model_is_mrope=False,
            attention_arch=AttentionArch.MHA,
            is_encoder_decoder=False,
            dtype=torch.bfloat16,
        ),
        device="cuda",
        page_size=1,
        kv_cache_dtype=torch.bfloat16,
        beam_trie_compact_enabled=True,
        attn_backend=hybrid,
        sliding_window_size=None,
        prefill_attention_backend_str="fa4",
        decode_attention_backend_str="flashinfer",
    )


class TestFusedPrefillCapability(CustomTestCase):
    def test_capability_fallback_precedes_sibling_reservation(self):
        """A disabled runner must leave both token budgets and the KV mapping intact."""
        trie = BeamTrieConstraint(
            TrieOutputHeadConfig("", 10, 3, 3),
            torch.ones(3, dtype=torch.bool),
            torch.ones((3, 3), dtype=torch.bool),
            torch.ones((9, 3), dtype=torch.bool),
            None,
            (3, 9, 27),
        )
        pool = SimpleNamespace(
            device="cpu", req_to_token=torch.tensor([[1, 2, 3, 4, 5, 6]])
        )
        coordinator = BeamCoordinator(
            model_config=_ModelConfig,
            spec_algorithm=None,
            dllm_enabled=False,
            max_req_len=64,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=None,
            tree_cache=None,
            future_map=None,
            trie_constraint=trie,
            mode="fused_prefill_pruned",
            order="sorted",
            _num_live_groups=1,
        )
        runner = _make_runner()
        parallel = SimpleNamespace(tp_size=1, enable_prefill_cp=False)
        group = SimpleNamespace(beam_width=2, max_new_tokens=3, num_generated=0)
        req = SimpleNamespace(
            beam_group=group,
            extend_is_final=True,
            is_retracted=False,
            finished=lambda: False,
        )
        for enabled in (True, False):
            with self.subTest(compact_head=enabled):
                runner.beam_trie_compact_enabled = enabled
                with patch(
                    "sglang.srt.runtime_context.get_parallel", return_value=parallel
                ):
                    coordinator.configure_fused_prefill(runner)
                adder = PrefillAdder.__new__(PrefillAdder)
                adder.rem_input_tokens = adder.rem_chunk_tokens = 3
                adder.num_mixed_decode_tokens = 0
                adder.mixed_input_credit = adder.mixed_chunk_credit = 0
                adder.fused_prefill_kv_budget = 8
                adder.memory_budget = SimpleNamespace(total_offset=0)
                batch = SimpleNamespace(
                    reqs=[req],
                    device="cpu",
                    forward_mode=ForwardMode.EXTEND,
                    input_ids=torch.tensor([6, 7, 8, 9]),
                    input_embeds=None,
                    return_logprob=False,
                    prefill_input_ids_cpu=None,
                    req_to_token_pool=pool,
                    req_pool_indices=torch.tensor([0]),
                    tree_cache=None,
                    seq_lens=torch.tensor([6]),
                    seq_lens_cpu=torch.tensor([6]),
                    orig_seq_lens=torch.tensor([6]),
                    prefix_lens=[2],
                    extend_lens=[4],
                    extend_num_tokens=4,
                    out_cache_loc=torch.tensor([3, 4, 5, 6]),
                    qrp_fused_prefill_plan=None,
                )
                with patch(
                    "sglang.srt.mem_cache.allocation.alloc_token_slots",
                    return_value=torch.tensor([7, 8, 9]),
                ) as allocate:
                    coordinator.maybe_prepare_fused_prefill(batch, adder)
                self.assertEqual(allocate.call_count, int(enabled))
                self.assertEqual(adder.rem_input_tokens, 0 if enabled else 3)
                self.assertEqual(adder.rem_chunk_tokens, 0 if enabled else 3)
                self.assertEqual(batch.extend_num_tokens, 7 if enabled else 4)
                self.assertEqual(batch.seq_lens.tolist(), [7 if enabled else 6])
                self.assertEqual(
                    batch.input_ids.tolist(), list(range(6, 13 if enabled else 10))
                )
                self.assertEqual(
                    batch.out_cache_loc.tolist(), list(range(3, 10 if enabled else 7))
                )
                if enabled:
                    self.assertEqual(
                        batch.qrp_fused_prefill_plan.projected_output_rows, 3
                    )
                else:
                    self.assertIsNone(batch.qrp_fused_prefill_plan)

    def test_fused_capability_dispatch(self):
        """A valid decode backend cannot make a different prefill backend safe."""
        runner = _make_runner()
        hybrid = runner.attn_backend
        fa = hybrid.prefill_backend
        layer = runner.model.attn
        parallel = SimpleNamespace(tp_size=1, enable_prefill_cp=False)
        with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
            for mode in ("fused_prefill", "fused_prefill_pruned"):
                with self.subTest(mode=mode):
                    self.assertIsNone(fused_prefill_unsupported_reason(runner, mode))
                # Keep the advertised FA4 name even when the live runner differs.
                for obj, key, value, reason in (
                    (
                        hybrid,
                        "prefill_backend",
                        hybrid.decode_backend,
                        "FlashAttention",
                    ),
                    (runner.model_config, "model_is_mrope", True, "mRoPE"),
                    (runner, "beam_trie_compact_enabled", False, "compact"),
                    (runner.model, "lm_head", torch.nn.Linear(2, 4), "compact"),
                    (parallel, "tp_size", 2, "TP"),
                    (parallel, "enable_prefill_cp", True, "parallel"),
                    (fa, "local_attn_builder", object(), "local"),
                    (fa, "fa_skip_kv_cache", True, "KV"),
                    (fa.kv_layers.layer(0).view, "kv_cache_layout", "hnd", "KV"),
                    (layer, "logit_cap", 1.0, "attention"),
                    (layer, "v_head_dim", 128, "attention"),
                ):
                    with (
                        self.subTest(mode=mode, key=key),
                        patch.object(obj, key, value),
                    ):
                        self.assertIn(
                            reason, fused_prefill_unsupported_reason(runner, mode)
                        )

                with (
                    patch.object(layer, "k_scale", torch.tensor(1.5)),
                    patch.object(layer, "v_scale", torch.tensor(2.0)),
                    patch.object(fa, "kv_cache_dtype", torch.float8_e4m3fn),
                    patch.object(runner, "kv_cache_dtype", torch.float8_e4m3fn),
                ):
                    self.assertIn("KV", fused_prefill_unsupported_reason(runner, mode))


if __name__ == "__main__":
    unittest.main()
