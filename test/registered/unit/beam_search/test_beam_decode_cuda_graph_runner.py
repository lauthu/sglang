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
    BeamDecodeCudaGraphRunner,
    BeamGraphInputs,
    FixedWidthGraphConfig,
    FixedWidthSharedContextInput,
    MultiWidthSharedContextInput,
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
from sglang.srt.model_executor.runner.shape_key import ShapeKey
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
                self._assert_bucket_loaded(captured_bucket, batch_bucket)

    def _assert_bucket_loaded(self, captured_bucket, batch_bucket):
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

    def test_multiwidth_two_replays(self):
        """Changing group order must refresh row mappings and slots in the same graphs."""
        inputs = BeamGraphInputs(
            trie_levels_input=TrieLevelsInput(max_rows=7, device="cpu"),
            shared_context_input=MultiWidthSharedContextInput(
                max_rows=7,
                device="cpu",
                widths=(2, 5),
                max_context_len=4,
                max_decode_len=3,
            ),
        )
        captured = inputs.prepare_capture_inputs(7)
        for step, rows in enumerate(
            ([[0, 2], [1, 3, 4, 5, 6]], [[0, 2, 3, 4, 5], [1, 6]])
        ):
            buckets = []
            for group_rows in rows:
                bucket = _metadata(
                    [1 + step], [2 - step], width=len(group_rows)
                ).buckets[0]
                bucket.row_indices[0] = torch.tensor(group_rows)
                bucket.context_slots.add_(1000 * step)
                bucket.decode_slots.add_(1000 * step)
                buckets.append(bucket)
            live = BeamForwardInputs(
                torch.arange(7) % 2 + step, BeamAttentionMetadata(buckets, 7)
            )
            self.assertTrue(inputs.can_replay(live, graph_size=7))
            inputs.load_replay_inputs(live)
            self.assertEqual(captured.trie_levels.tolist(), live.trie_levels.tolist())
            for bucket in captured.attention_metadata.buckets:
                source = next(b for b in buckets if b.beam_width == bucket.beam_width)
                self._assert_bucket_loaded(bucket, source)

    def test_unique_width_decomposition(self):
        """A middle width can be unique or alias a sum of other group widths."""
        shared = MultiWidthSharedContextInput(
            max_rows=17,
            device="cpu",
            widths=(8, 5, 2),
            max_context_len=4,
            max_decode_len=3,
        )
        self.assertTrue(shared.can_capture(5))
        self.assertTrue(shared.can_replay(_metadata([1], [1], width=5), graph_size=5))
        # 8 = 4*2, and adding 5 to either decomposition is still ambiguous.
        for size in (8, 13):
            self.assertFalse(shared.can_capture(size))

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


class TestBeamDecodeDispatch(CustomTestCase):
    @staticmethod
    def _runner(sizes):
        runner = BeamDecodeCudaGraphRunner.__new__(BeamDecodeCudaGraphRunner)
        runner._beam_graph_inputs = BeamGraphInputs(
            trie_levels_input=None,
            shared_context_input=MultiWidthSharedContextInput(
                max_rows=max(sizes),
                device="cpu",
                widths=(256, 1800),
                max_context_len=4,
                max_decode_len=3,
            ),
        )
        runner._captured_beam_sizes = set()
        runner.model_runner = SimpleNamespace(
            model=None, spec_algorithm=SimpleNamespace(is_ngram=lambda: False)
        )
        runner.disable_padding = runner.ragged_verify_mode = False
        runner.require_mlp_tp_gather = runner.require_mlp_sync = False
        runner.is_encoder_decoder = runner.enable_two_batch_overlap = False
        runner.record_nolora_graph = False
        runner._verify_logits_processor = None
        runner.attention_variant_sizes = {256}
        runner.attention_graph_variants = SimpleNamespace(select=lambda batch: "short")
        runner.max_bs = max(sizes)
        runner.capture_bs = sizes
        keys = set()
        runner.backend = SimpleNamespace(can_run=lambda batch, key: key in keys)

        def capture(self, size, forward, variant_label, attention_variant):
            keys.add(ShapeKey(size, variant_label, attention_variant))

        with patch.object(DecodeCudaGraphRunner, "capture_one_shape", capture):
            for size in sizes:
                runner.capture_one_shape(
                    size, None, attention_variant="short" if size == 256 else None
                )
        return runner, keys

    @staticmethod
    def _batch(size, beam=None):
        return SimpleNamespace(
            batch_size=size, replace_embeds=None, spec_info=None, beam=beam
        )

    def test_ordinary_padded_key_missing(self):
        """Padding to a beam-only bucket must not try to replay ordinary decode."""
        runner, keys = self._runner([1, 8, 256, 1800])
        ordinary = ShapeKey(256, attention_variant="short")
        self.assertIn(ordinary, keys)
        for size in (8, 9, 16, 17, 256):
            self.assertTrue(runner.can_run_graph(self._batch(size)))
        keys.remove(ordinary)
        keys.add(ShapeKey(256, attention_variant="long"))
        self.assertTrue(runner.can_run_graph(self._batch(8)))
        for size in (9, 16, 256):
            self.assertFalse(runner.can_run_graph(self._batch(size)))
        for width in (256, 1800):
            beam = BeamForwardInputs(attention_metadata=_metadata([1], [1], width))
            self.assertTrue(runner.can_run_graph(self._batch(width, beam)))

        runner, _ = self._runner([1, 8, 12, 16, 256])
        self.assertTrue(runner.can_run_graph(self._batch(9)))
        runner.disable_padding = True
        self.assertFalse(runner.can_run_graph(self._batch(9)))
        self.assertTrue(runner.can_run_graph(self._batch(12)))

    def test_no_beam_bucket(self):
        """A grid below every beam width still serves ordinary decode."""
        runner, _ = self._runner([1, 2, 4, 8])
        with self.assertLogs(BeamDecodeCudaGraphRunner.__module__, level="WARNING"):
            runner._log_captured_beam_graphs()
        self.assertTrue(runner.can_run_graph(self._batch(7)))
        beam = BeamForwardInputs(attention_metadata=_metadata([1], [1], 256))
        self.assertFalse(runner.can_run_graph(self._batch(256, beam)))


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
