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

from sglang.kernels.ops.attention.beam_shared_context_variable_width import TILE_FIELDS
from sglang.srt.beam_search import trie_output_head
from sglang.srt.beam_search.batch_tail import append_beam_tail
from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
    BeamGraphInputs,
    FixedWidthGraphConfig,
    FixedWidthSharedContextInput,
    TrieLevelsInput,
)
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
from sglang.srt.beam_search.shared_context_attention import (
    BeamAttentionBucket,
    BeamAttentionMetadata,
)
from sglang.srt.beam_search.shared_context_attention_variable_width import (
    StreamKGrid,
    VariableWidthSharedContextInput,
    build_variable_width_metadata,
)
from sglang.srt.beam_search.trie_config import compact_frontier_width
from sglang.srt.model_executor.forward_mode import ForwardMode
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

    def _mixed_trie_batch(self, valid_roots):
        # Two D2 requests and a D3 request that has expanded back to full width.
        groups = [BeamGroup(beam_width=w, max_new_tokens=3) for w in (5, 2, 4)]
        members = torch.arange(3, 11).split((4, 1, 3))
        for group, depth, rows in zip(groups, (1, 1, 2), members, strict=True):
            group.prompt_len = 5
            group.num_generated = depth
            group.first_decode_width = compact_frontier_width(
                group.beam_width, valid_roots
            )
            if depth == 1:
                group.active_width = group.first_decode_width
            group.member_rows = group.member_rows_cpu = rows
        lens = torch.tensor([6, 6, 7])
        batch = SimpleNamespace(
            reqs=[SimpleNamespace(beam_group=g) for g in groups],
            forward_mode=ForwardMode.DECODE,
            device=torch.device("cpu"),
            beam_tail=None,
            req_pool_indices=torch.arange(3),
            req_pool_indices_cpu=torch.arange(3),
            seq_lens=lens,
            seq_lens_cpu=lens,
            orig_seq_lens=lens,
        )
        append_beam_tail(batch)
        runner = SimpleNamespace(beam_trie_compact_enabled=True, model_config=None)
        with patch.object(
            trie_output_head,
            "get_beam_trie_config",
            return_value=SimpleNamespace(num_codebooks=3, codebook_size=8),
        ):
            levels = trie_output_head.build_trie_row_levels(batch, runner)
        return batch, levels

    def test_variable_width_replays_mixed_d2_and_d3_widths(self):
        """Both variable-width kernels see 9 active rows in a graph of 10, with 11 reserved."""
        batch, levels = self._mixed_trie_batch(valid_roots=3)
        # Slots 5 and 6 stay reserved for the first request's D3.
        self.assertEqual(batch.req_pool_indices.tolist(), [0, 1, 2, 3, 4, 7, 8, 9, 10])
        for grid in (None, StreamKGrid(q_heads=1, num_ctas=2)):
            with self.subTest(grid=grid):
                beam = BeamForwardInputs(
                    levels, build_variable_width_metadata(batch, stream_k_grid=grid)
                )
                inputs = BeamGraphInputs(
                    trie_levels_input=TrieLevelsInput(max_rows=10, device="cpu"),
                    shared_context_input=VariableWidthSharedContextInput(
                        max_rows=10, device="cpu", stream_k_grid=grid
                    ),
                    logits_in_lm_head_dtype=False,
                )
                captured = inputs.prepare_capture_inputs(10)
                self.assertTrue(inputs.can_replay(beam, graph_size=10))
                inputs.load_replay_inputs(beam)

                parts = captured.attention_metadata.parts
                torch.testing.assert_close(
                    parts.plan, beam.attention_metadata.parts.plan
                )
                self.assertEqual(parts.row_count.item(), 9)
                self.assertEqual(
                    captured.trie_levels[:9].tolist(), [1, 1, 2, 1, 1, 1, 2, 2, 2]
                )
                tiles = parts.tiles.view(-1, TILE_FIELDS)[: parts.tile_count.item()]
                self.assertEqual(
                    tiles[:, :3].tolist(), [[0, 3, 2], [1, 5, 1], [2, 6, 3]]
                )

    def test_leader_only_frontiers_keep_their_own_tiles(self):
        batch, levels = self._mixed_trie_batch(valid_roots=1)
        self.assertEqual(batch.req_pool_indices.tolist(), [0, 1, 2, 8, 9, 10])
        self.assertEqual(levels.tolist(), [1, 1, 2, 2, 2, 2])
        parts = build_variable_width_metadata(batch, stream_k_grid=None).parts
        self.assertEqual(parts.row_count.item(), 6)
        tiles = parts.tiles.view(-1, TILE_FIELDS)
        self.assertEqual(tiles[:, :3].tolist(), [[0, 3, 0], [1, 3, 0], [2, 3, 3]])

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
