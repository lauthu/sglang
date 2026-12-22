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
"""Beam decode graph inputs: loading a batch, and which batches replay."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
    BEAM_GRAPH_VARIANT,
    BeamDecodeCudaGraphRunner,
    BeamGraphInputs,
    FixedWidthGraphConfig,
    FixedWidthSharedContextInput,
    TrieLevelsInput,
)
from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
from sglang.srt.beam_search.shared_context_attention import (
    BeamAttentionBucket,
    BeamAttentionMetadata,
)
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CONFIG = FixedWidthGraphConfig(beam_width=2, max_context_len=4, max_decode_len=3)


def _inputs(max_rows, *, trie_head=True) -> BeamGraphInputs:
    return BeamGraphInputs(
        trie_levels_input=(
            TrieLevelsInput(max_rows=max_rows, device="cpu") if trie_head else None
        ),
        shared_context_input=FixedWidthSharedContextInput(
            max_rows=max_rows, device="cpu", config=CONFIG
        ),
        logits_in_lm_head_dtype=False,
    )


def _metadata(prompt_lens, decode_lens, width=2) -> BeamAttentionMetadata:
    groups, steps = len(prompt_lens), max(decode_lens)
    return BeamAttentionMetadata(
        num_rows=groups * width,
        buckets=[
            BeamAttentionBucket(
                row_indices=torch.arange(groups * width, dtype=torch.int32)
                .view(groups, width)
                .flip(1),
                context_slots=100 + torch.arange(sum(prompt_lens), dtype=torch.int32),
                context_cu_seqlens=torch.tensor(
                    [0, *itertools.accumulate(prompt_lens)], dtype=torch.int32
                ),
                decode_slots=200
                + torch.arange(groups * width * steps, dtype=torch.int32).view(
                    groups, width * steps
                ),
                beam_width=width,
                decode_lens=torch.tensor(decode_lens, dtype=torch.int32),
            )
        ],
    )


class TestBeamOnlyDecodeGraphs(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.runner = object.__new__(BeamDecodeCudaGraphRunner)
        self.runner._beam_graph_inputs = _inputs(8)
        self.runner._beam_only = True
        self.runner._capturing_beam_graph = False

    def test_capture_keys_and_eager_fallback(self):
        """A padded ordinary or mixed batch must never replay a missing graph."""
        keys = []

        def capture(runner, size, forward, variant_label, attention_variant):
            keys.append((size, variant_label, runner._capturing_beam_graph))

        with patch.object(DecodeCudaGraphRunner, "capture_one_shape", capture):
            for size in (1, 2, 3, 4):
                self.runner.capture_one_shape(size, None)
            self.assertEqual(
                keys, [(2, BEAM_GRAPH_VARIANT, True), (4, BEAM_GRAPH_VARIANT, True)]
            )
            self.assertFalse(self.runner._capturing_beam_graph)
            for disable_padding in (False, True):
                self.runner.disable_padding = disable_padding
                self.assertFalse(
                    self.runner.can_run_graph(SimpleNamespace(beam=None, batch_size=2))
                )

            keys.clear()
            self.runner._beam_only = False
            self.runner.capture_one_shape(2, None)
            self.assertEqual(keys, [(2, None, False), (2, BEAM_GRAPH_VARIANT, True)])

    def test_filter_after_alignment_and_pool_clamp(self):
        """A clamped last bucket can be ineligible even if every configured size fits."""
        with patch.object(
            DecodeCudaGraphRunner,
            "_get_capture_batch_sizes",
            return_value=([1, 2, 4, 5], [1, 2]),
        ) as sizes:
            self.assertEqual(self.runner._get_capture_batch_sizes(), ([2, 4], [2]))
            sizes.return_value = ([1], [])
            with self.assertRaisesRegex(ValueError, "No decode graph size"):
                self.runner._get_capture_batch_sizes()

    def test_shared_output_omitted_only_with_eligible_beam_graphs(self):
        from sglang.srt.environ import envs
        from sglang.srt.model_executor import graph_shared_output, model_runner
        from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig

        mr = object.__new__(model_runner.ModelRunner)
        mr.device = "cpu"
        mr.decode_graph_runner_cls = BeamDecodeCudaGraphRunner
        mr.beam_trie_compact_enabled = True
        cfg = CudaGraphConfig()
        cfg.decode.backend = Backend.FULL
        cfg.decode.bs = [2, 4]
        exec_config = SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=cfg))
        shared = graph_shared_output.GraphSharedOutput
        with (
            patch.object(model_runner, "get_exec", return_value=exec_config),
            patch.object(graph_shared_output, "get_exec", return_value=exec_config),
            patch.object(shared, "_process_shared", shared(device="cpu", max_rows=4)),
            envs.SGLANG_ENABLE_BEAM_ONLY_DECODE_GRAPH.override(True),
        ):
            mr.beam_only_decode_graphs = mr._resolve_beam_only_decode_graphs()
            self.assertIsNone(shared.create_for_model_runner(mr))
            for head, runner, backend, sizes in [
                (False, BeamDecodeCudaGraphRunner, Backend.FULL, [2]),
                (True, DecodeCudaGraphRunner, Backend.FULL, [2]),
                (True, BeamDecodeCudaGraphRunner, Backend.DISABLED, [2]),
                (True, BeamDecodeCudaGraphRunner, Backend.FULL, []),
            ]:
                mr.beam_trie_compact_enabled = head
                mr.decode_graph_runner_cls = runner
                cfg.decode.backend = backend
                cfg.decode.bs = sizes
                with self.assertRaisesRegex(ValueError, "BEAM_ONLY_DECODE_GRAPH"):
                    mr._resolve_beam_only_decode_graphs()

    def test_reject_dense_output_during_warmup(self):
        """An unsupported LM head must not pin a dense result for every beam size."""
        with self.assertRaisesRegex(RuntimeError, "compact trie logits"):
            self.runner._run_capture_tail_hooks(
                SimpleNamespace(beam_normalizer=None), None, 2
            )


class TestBeamGraphInputs(CustomTestCase):
    def test_loading_refreshes_every_tensor_the_graph_reads(self):
        for trie_head in (True, False):
            with self.subTest(trie_head=trie_head):
                inputs = _inputs(8, trie_head=trie_head)
                captured = inputs.prepare_capture_inputs(4)
                batch = BeamForwardInputs(
                    torch.tensor([1, 2, 1, 2]) if trie_head else None,
                    _metadata(prompt_lens=[1, 2], decode_lens=[1, 2]),
                )
                self.assertTrue(inputs.can_replay(batch, graph_size=4))
                inputs.load_replay_inputs(batch)

                if trie_head:
                    self.assertEqual(captured.trie_levels.tolist(), [1, 2, 1, 2])
                captured_bucket = captured.attention_metadata.buckets[0]
                batch_bucket = batch.attention_metadata.buckets[0]
                tensors = 0
                for field in msgspec.structs.fields(BeamAttentionBucket):
                    value = getattr(batch_bucket, field.name)
                    if not isinstance(value, torch.Tensor):
                        continue
                    tensors += 1
                    loaded = getattr(captured_bucket, field.name)[
                        tuple(map(slice, value.shape))
                    ]
                    self.assertEqual(loaded.tolist(), value.tolist(), field.name)
                self.assertEqual(tensors, 5)

    def test_only_a_batch_that_fits_the_graph_replays(self):
        inputs = _inputs(8)
        levels = torch.zeros(4, dtype=torch.int64)
        at_capacity = _metadata(
            prompt_lens=[CONFIG.max_context_len] * 2,
            decode_lens=[CONFIG.max_decode_len, 1],
        )
        self.assertTrue(
            inputs.can_replay(BeamForwardInputs(levels, at_capacity), graph_size=4)
        )

        two_widths = _metadata(prompt_lens=[1, 1], decode_lens=[1, 1])
        two_widths.buckets.append(two_widths.buckets[0])
        rejected = {
            "fewer rows than the graph": (
                levels,
                _metadata(prompt_lens=[1], decode_lens=[1]),
                4,
            ),
            "decode steps past the capacity": (
                levels,
                _metadata(
                    prompt_lens=[1, 1], decode_lens=[CONFIG.max_decode_len + 1, 1]
                ),
                4,
            ),
            "another beam width": (
                levels,
                _metadata(prompt_lens=[1], decode_lens=[1], width=4),
                4,
            ),
            "two widths in the batch": (levels, two_widths, 4),
        }
        for name, (trie_levels, metadata, graph_size) in rejected.items():
            with self.subTest(name):
                self.assertFalse(
                    inputs.can_replay(
                        BeamForwardInputs(trie_levels, metadata),
                        graph_size=graph_size,
                    )
                )


class TestFixedWidthSharedContextInput(CustomTestCase):
    def test_a_smaller_graph_captures_on_its_own_values(self):
        """A smaller graph reads the shared buffers at other offsets; what a larger
        graph's batch left there must not be captured."""
        shared_context_input = FixedWidthSharedContextInput(
            max_rows=8, device="cpu", config=CONFIG
        )
        shared_context_input.prepare_capture_inputs(8)
        shared_context_input.load_replay_inputs(
            _metadata(
                prompt_lens=[CONFIG.max_context_len] * 4,
                decode_lens=[CONFIG.max_decode_len] * 4,
            )
        )
        bucket = shared_context_input.prepare_capture_inputs(4).buckets[0]
        self.assertEqual(sorted(bucket.row_indices.flatten().tolist()), [0, 1, 2, 3])
        prompt_offsets = bucket.context_cu_seqlens.tolist()
        self.assertEqual(prompt_offsets[0], 0)
        self.assertEqual(prompt_offsets, sorted(prompt_offsets))
        self.assertLessEqual(prompt_offsets[-1], bucket.context_slots.numel())
        for decode_len in bucket.decode_lens.tolist():
            self.assertIn(decode_len, range(1, CONFIG.max_decode_len + 1))


if __name__ == "__main__":
    unittest.main()
