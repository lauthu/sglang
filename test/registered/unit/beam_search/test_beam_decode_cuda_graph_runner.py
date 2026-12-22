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
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch
from safetensors.torch import save_file

from sglang.srt.beam_search import shared_context_attention
from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
    BeamDecodeCudaGraphRunner,
    BeamGraphInputs,
    FixedWidthSharedContextInput,
    TrieLevelsInput,
)
from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
from sglang.srt.beam_search.shared_context_attention import (
    BeamAttentionBucket,
    BeamAttentionMetadata,
)
from sglang.srt.beam_search.trie_config import TRIE_OUTPUT_HEAD_FILENAME
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MAX_CONTEXT_LEN = 4
MAX_DECODE_LEN = 3


def _inputs(max_rows, *, trie_head=True) -> BeamGraphInputs:
    return BeamGraphInputs(
        logits_in_lm_head_dtype=False,
        trie_levels_input=(
            TrieLevelsInput(max_rows=max_rows, device="cpu") if trie_head else None
        ),
        shared_context_input=FixedWidthSharedContextInput(
            capture_sizes=list(range(1, max_rows + 1)),
            widths=(2,),
            max_context_len=MAX_CONTEXT_LEN,
            max_decode_len=MAX_DECODE_LEN,
            device="cpu",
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

    @staticmethod
    def _create_graph_inputs(
        *,
        roots=None,
        mode="compact_d2",
        kernel="default",
        extra=None,
        width=1800,
        sizes=(256, 1800, 2056),
    ):
        class Model:
            hf_config = SimpleNamespace(beam_trie_output_head=roots is not None)
            revision = None
            is_draft_model = False
            vocab_size = 2048
            context_len = MAX_CONTEXT_LEN

        runner = SimpleNamespace(
            model_config=Model(),
            device="cpu",
            lora_manager=None,
            beam_trie_compact_enabled=False,
        )
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(
                shared_context_attention, "supports_shared_context", return_value=True
            ),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            envs.SGLANG_BEAM_FIRST_LEVEL_MODE.override(mode),
            envs.SGLANG_BEAM_SHARED_CONTEXT_KERNEL.override(kernel),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(width),
            envs.SGLANG_BEAM_DECODE_GRAPH_EXTRA_WIDTHS.override(extra),
            envs.SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY.override(3),
        ):
            runner.model_config.model_path = path
            if roots is not None:
                # The codebook size is an upper bound, not the active width.
                save_file(
                    {"root_token_ids": torch.arange(roots, dtype=torch.int32)},
                    str(Path(path) / TRIE_OUTPUT_HEAD_FILENAME),
                    metadata=dict(
                        format_version="1",
                        token_start="0",
                        codebook_size="512",
                        num_codebooks="3",
                    ),
                )
            return BeamGraphInputs.create(runner, list(sizes))

    def test_trie_only_graph_allows_padding(self):
        inputs = BeamGraphInputs(
            logits_in_lm_head_dtype=False,
            trie_levels_input=TrieLevelsInput(max_rows=4, device="cpu"),
            shared_context_input=None,
        )
        captured = inputs.prepare_capture_inputs(4)
        batch = BeamForwardInputs(trie_levels=torch.tensor([1, 2, 1]))
        self.assertTrue(inputs.can_replay(batch, graph_size=4))
        inputs.load_replay_inputs(batch)
        self.assertEqual(captured.trie_levels.tolist(), [1, 2, 1, 0])
        self.assertFalse(inputs.can_replay(BeamForwardInputs(), graph_size=4))
        batch.attention_metadata = _metadata([1], [1], 3)
        self.assertFalse(inputs.can_replay(batch, graph_size=4))

    def test_single_width_uses_only_capturable_sizes(self):
        inputs = self._create_graph_inputs(mode="native", width=4, sizes=(4, 1023))
        self.assertTrue(inputs.can_capture(4))
        self.assertFalse(inputs.can_capture(8))
        self.assertFalse(inputs.can_capture(1023))
        self.assertFalse(
            inputs.can_replay(
                BeamForwardInputs(attention_metadata=_metadata([1, 1], [1, 1], 4)),
                graph_size=8,
            )
        )
        # The large ordinary padding target must not reserve 255 groups.
        bucket = inputs.prepare_capture_inputs(4).attention_metadata.buckets[0]
        self.assertEqual(
            bucket.decode_slots.untyped_storage().nbytes(), bucket.decode_slots.nbytes
        )

    def test_kernel_specific_graph_inputs(self):
        from sglang.srt.beam_search.shared_context_attention_variable_width import (
            VariableWidthSharedContextInput,
        )

        # The fixed-layout config is ignored even when it would be invalid.
        inputs = self._create_graph_inputs(
            roots=256,
            kernel="variable_width",
            width=None,
            extra="invalid",
            sizes=(4096,),
        )
        self.assertTrue(inputs.can_capture(4096))
        self.assertIsInstance(
            inputs.shared_context_input, VariableWidthSharedContextInput
        )
        self.assertFalse(inputs.prepare_capture_inputs(4096).logits_in_lm_head_dtype)

        fixed = self._create_graph_inputs(roots=256, kernel="split_kv")
        self.assertTrue(fixed.can_capture(256))
        self.assertTrue(fixed.can_capture(2056))
        self.assertFalse(fixed.prepare_capture_inputs(256).logits_in_lm_head_dtype)

    def test_non_trie_graph_keeps_fast_vocab_dtype(self):
        for enabled in (False, True):
            with envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(enabled):
                inputs = self._create_graph_inputs(width=4, sizes=(4,))
                self.assertEqual(
                    inputs.prepare_capture_inputs(4).logits_in_lm_head_dtype, enabled
                )

    def test_compact_graph_widths(self):
        for mode, roots, extra, narrow in (
            (" Compact_D2 ", 256, None, True),
            ("compact_d2", 256, "", False),
            ("compact_d2", 256, "384", False),
            ("native", 256, None, False),
            ("native", None, "256, 256", True),
        ):
            with self.subTest(mode=mode, roots=roots, extra=extra):
                inputs = self._create_graph_inputs(roots=roots, mode=mode, extra=extra)
                for width in (256, 1800):
                    beam = BeamForwardInputs(
                        attention_metadata=_metadata([1], [1], width)
                    )
                    eligible = width == 1800 or narrow
                    self.assertEqual(inputs.can_capture(width), eligible)
                    self.assertEqual(
                        inputs.can_replay(beam, graph_size=width), eligible
                    )
                self.assertEqual(inputs.can_capture(2056), narrow)

    def test_explicit_width_replaces_inference(self):
        inputs = self._create_graph_inputs(roots=256, extra="128")
        self.assertTrue(inputs.can_capture(256))
        for width, groups in ((256, 1), (128, 2)):
            metadata = _metadata([1] * groups, [1] * groups, width)
            self.assertEqual(
                inputs.can_replay(
                    BeamForwardInputs(attention_metadata=metadata), graph_size=256
                ),
                width == 128,
            )

    def test_auto_width_keeps_full_width_graph(self):
        for roots in (1, 2, 4, 5):
            with self.subTest(roots=roots):
                inputs = self._create_graph_inputs(
                    roots=roots, width=4, sizes=(1, 2, 4, 5)
                )
                self.assertEqual(inputs.can_capture(2), roots == 2)
                self.assertFalse(inputs.can_capture(1))
                self.assertFalse(inputs.can_capture(5))
                # One D3 group and two D2 groups can have the same row count.
                for groups in (1, 2):
                    metadata = _metadata([1] * groups, [1] * groups, width=4 // groups)
                    self.assertEqual(
                        inputs.can_replay(
                            BeamForwardInputs(attention_metadata=metadata), graph_size=4
                        ),
                        groups == 1,
                    )

    def test_missing_compact_bucket(self):
        with self.assertLogs(
            BeamDecodeCudaGraphRunner.__module__, level="WARNING"
        ) as logs:
            inputs = self._create_graph_inputs(roots=256, sizes=(1800,))
        self.assertIn("--cuda-graph-bs-decode", logs.output[0])
        self.assertFalse(inputs.can_capture(256))
        self.assertTrue(inputs.can_capture(1800))

    def test_invalid_extra_widths(self):
        for value in ("256,invalid", "1", "0", "-1"):
            with (
                self.subTest(extra=value),
                self.assertRaisesRegex(
                    ValueError, "SGLANG_BEAM_DECODE_GRAPH_EXTRA_WIDTHS"
                ),
            ):
                self._create_graph_inputs(extra=value)

    def test_mixed_width_reloads(self):
        """Reordering groups must refresh the same graph's row maps and slots."""
        inputs = BeamGraphInputs(
            logits_in_lm_head_dtype=False,
            trie_levels_input=TrieLevelsInput(max_rows=7, device="cpu"),
            shared_context_input=FixedWidthSharedContextInput(
                capture_sizes=[7],
                device="cpu",
                widths=(2, 5),
                max_context_len=4,
                max_decode_len=2,
            ),
        )
        captured = inputs.prepare_capture_inputs(7)
        graphs = captured.attention_metadata.buckets
        self.assertEqual(
            sorted(i for b in graphs for i in b.row_indices.flatten().tolist()),
            list(range(7)),
        )

        for step, rows in enumerate(
            ([[0, 2], [1, 3, 4, 5, 6]], [[0, 2, 3, 4, 5], [1, 6]])
        ):
            live = {}
            levels = torch.empty(7, dtype=torch.int64)
            for indices in rows:
                width = len(indices)
                depth = 1 if width == 2 else 2
                levels[indices] = depth
                bucket = _metadata([1 + step], [depth], width).buckets[0]
                bucket.row_indices[0] = torch.tensor(indices)
                bucket.context_slots.add_(1000 * step + width)
                bucket.decode_slots.add_(1000 * step + width)
                live[width] = bucket
            beam = BeamForwardInputs(
                levels, BeamAttentionMetadata(list(live.values()), 7)
            )
            self.assertTrue(inputs.can_replay(beam, graph_size=7))
            inputs.load_replay_inputs(beam)
            self.assertEqual(captured.trie_levels.tolist(), levels.tolist())
            for bucket in graphs:
                self._assert_bucket_loaded(bucket, live[bucket.beam_width])

        # Seven rows may also arrive as one unsupported group.
        self.assertFalse(
            inputs.can_replay(
                BeamForwardInputs(levels, _metadata([1], [1], 7)), graph_size=7
            )
        )

    def test_ambiguous_sizes_fall_back(self):
        shared = FixedWidthSharedContextInput(
            capture_sizes=[5, 8, 13],
            device="cpu",
            widths=(8, 5, 2),
            max_context_len=4,
            max_decode_len=2,
        )
        self.assertTrue(shared.can_capture(5))
        # Eight rows can hold one group of eight or four groups of two.
        # Adding another five-row group cannot resolve that ambiguity.
        for size in (8, 13):
            self.assertFalse(shared.can_capture(size))
        self.assertFalse(shared.can_replay(_metadata([1], [1], 8), graph_size=8))

    def test_only_a_batch_that_fits_the_graph_replays(self):
        inputs = _inputs(8)
        levels = torch.zeros(4, dtype=torch.int64)
        at_capacity = _metadata(
            prompt_lens=[MAX_CONTEXT_LEN] * 2,
            decode_lens=[MAX_DECODE_LEN, 1],
        )
        self.assertTrue(
            inputs.can_replay(BeamForwardInputs(levels, at_capacity), graph_size=4)
        )

        two_widths = _metadata(prompt_lens=[1, 1], decode_lens=[1, 1])
        two_widths.buckets.append(two_widths.buckets[0])
        mismatched = _metadata(prompt_lens=[1, 1], decode_lens=[1, 1])
        bucket = mismatched.buckets[0]
        bucket.decode_slots = bucket.decode_slots[:1]
        nonflat = _metadata(prompt_lens=[1, 1], decode_lens=[1, 1])
        nonflat.buckets[0].context_slots = nonflat.buckets[0].context_slots.view(2, 1)
        rejected = {
            "missing trie levels": (None, at_capacity, 4),
            "non-flat context slots": (levels, nonflat, 4),
            "wrong number of decode groups": (levels, mismatched, 4),
            "prompt slots past the capacity": (
                levels,
                _metadata(prompt_lens=[MAX_CONTEXT_LEN + 1] * 2, decode_lens=[1, 1]),
                4,
            ),
            "fewer rows than the graph": (
                levels,
                _metadata(prompt_lens=[1], decode_lens=[1]),
                4,
            ),
            "decode steps past the capacity": (
                levels,
                _metadata(prompt_lens=[1, 1], decode_lens=[MAX_DECODE_LEN + 1, 1]),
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
    def _init_runner(sizes):
        def init(self, model_runner):
            self.model_runner = model_runner
            self.capture_bs = sizes
            self.max_bs = max(sizes)

        model_runner = SimpleNamespace(
            model=None, spec_algorithm=SimpleNamespace(is_ngram=lambda: False)
        )
        with patch.object(DecodeCudaGraphRunner, "__init__", init):
            return BeamDecodeCudaGraphRunner(model_runner)

    @classmethod
    def _runner(cls, sizes):
        runner = cls._init_runner(sizes)
        runner._beam_graph_inputs = BeamGraphInputs(
            logits_in_lm_head_dtype=False,
            trie_levels_input=None,
            shared_context_input=FixedWidthSharedContextInput(
                capture_sizes=sizes,
                device="cpu",
                widths=(256, 1800),
                max_context_len=4,
                max_decode_len=3,
            ),
        )
        runner.disable_padding = runner.ragged_verify_mode = False
        runner.require_mlp_tp_gather = runner.require_mlp_sync = False
        runner.is_encoder_decoder = runner.enable_two_batch_overlap = False
        runner.record_nolora_graph = False
        runner._verify_logits_processor = None
        runner.attention_variant_sizes = {256}
        runner.attention_graph_variants = SimpleNamespace(select=lambda batch: "short")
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

    def test_recapture_keeps_graph_buffers(self):
        runner = self._init_runner([256, 1800])
        with (
            patch.object(BeamGraphInputs, "create") as create,
            patch.object(DecodeCudaGraphRunner, "capture") as capture,
        ):
            runner.capture()
            runner.capture()
        create.assert_called_once_with(runner.model_runner, runner.capture_bs)
        self.assertEqual(capture.call_count, 2)

    def test_missing_padded_key(self):
        """An ordinary batch cannot reuse a beam or other attention variant."""
        runner, keys = self._runner([8, 256, 1800])
        ordinary = self._batch(9)
        beam = self._batch(
            256, BeamForwardInputs(attention_metadata=_metadata([1], [1], 256))
        )
        self.assertTrue(runner.can_run_graph(ordinary))
        self.assertTrue(runner.can_run_graph(beam))
        keys.remove(ShapeKey(256, attention_variant="short"))
        keys.add(ShapeKey(256, attention_variant="long"))
        self.assertFalse(runner.can_run_graph(ordinary))
        self.assertTrue(runner.can_run_graph(beam))
        self.assertTrue(runner.can_run_graph(self._batch(8)))

    def test_trie_levels_can_pad_but_fixed_layouts_cannot(self):
        runner, _ = self._runner([8, 256, 1800])
        metadata = _metadata([1, 1], [1, 1], width=256)
        shared = self._batch(512, BeamForwardInputs(attention_metadata=metadata))
        self.assertFalse(runner.can_run_graph(shared))

        # There is a beam key at 1800, but no exact key at 512.
        runner._beam_graph_inputs = BeamGraphInputs(
            logits_in_lm_head_dtype=False,
            trie_levels_input=TrieLevelsInput(max_rows=1800, device="cpu"),
            shared_context_input=None,
        )
        trie = self._batch(
            512, BeamForwardInputs(trie_levels=torch.ones(512, dtype=torch.int64))
        )
        self.assertTrue(runner.can_run_graph(trie))
        runner.disable_padding = True
        self.assertFalse(runner.can_run_graph(trie))

    def test_no_beam_bucket(self):
        runner, _ = self._runner([1, 2, 4, 8])
        with self.assertLogs(BeamDecodeCudaGraphRunner.__module__, level="WARNING"):
            runner._log_captured_beam_graphs()
        self.assertTrue(runner.can_run_graph(self._batch(7)))


class TestFixedWidthSharedContextInput(CustomTestCase):
    def test_a_smaller_graph_captures_on_its_own_values(self):
        """A smaller graph reads the shared buffers at other offsets; what a larger
        graph's batch left there must not be captured."""
        shared_context_input = _inputs(8).shared_context_input
        shared_context_input.prepare_capture_inputs(8)
        shared_context_input.load_replay_inputs(
            _metadata(
                prompt_lens=[MAX_CONTEXT_LEN] * 4,
                decode_lens=[MAX_DECODE_LEN] * 4,
            )
        )
        bucket = shared_context_input.prepare_capture_inputs(4).buckets[0]
        self.assertEqual(sorted(bucket.row_indices.flatten().tolist()), [0, 1, 2, 3])
        prompt_offsets = bucket.context_cu_seqlens.tolist()
        self.assertEqual(prompt_offsets[0], 0)
        self.assertEqual(prompt_offsets, sorted(prompt_offsets))
        self.assertLessEqual(prompt_offsets[-1], bucket.context_slots.numel())
        for decode_len in bucket.decode_lens.tolist():
            self.assertIn(decode_len, range(1, MAX_DECODE_LEN + 1))


if __name__ == "__main__":
    unittest.main()
