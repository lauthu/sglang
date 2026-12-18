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
"""End-to-end Two-Stage MegaBeamSelection (compute_beam_trie_logits + BeamCoordinator) vs default path."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.fork import remap_kv_mapping
from sglang.srt.beam_search.forward_inputs import (
    asks_logits_in_lm_head_dtype,
)
from sglang.srt.beam_search.joint_select import FinalSelect
from sglang.srt.beam_search.logits_capture import (
    BeamLogitsCapture,
    capture_pre_sample_logits,
)
from sglang.srt.beam_search.mega_selection import (
    MegaBeamSelector,
    MegaVocabBeamSelector,
    _prepare_single_kernel,
    _uses_tiled_vocab_head,
    defer_mega_merge,
)
from sglang.srt.beam_search.selection_cuda_graph import TrieSelectionGraphCache
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint, _SparseLevel2
from sglang.srt.beam_search.trie_output_head import (
    BeamTrieOutputHead,
    compute_beam_trie_logits,
)
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.device import async_h2d
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

TOKEN_START = 1000
CODEBOOK = 64
VOCAB = 16384
HIDDEN = 1024
PROMPT_LEN = 5
POOL_ROWS = 512
MIXED_WIDTHS = (8, 100, 16, 64)


class _Req(SimpleNamespace):
    """Weak-referenceable stand-in for Req."""


class _ReqToTokenPool:
    def __init__(self, num_groups):
        self.device = torch.device("cuda")
        self.req_to_token = torch.arange(
            POOL_ROWS * 16, dtype=torch.int32, device="cuda"
        ).view(POOL_ROWS, 16)
        self._next_row = num_groups

    def alloc_rows(self, n):
        rows = list(range(self._next_row, self._next_row + n))
        self._next_row += n
        return rows

    def available_size(self):
        return POOL_ROWS - self._next_row


class _Storage:
    def __init__(self, pool):
        self.take_rows = pool.alloc_rows


class _DenseModelConfig:
    hf_config = SimpleNamespace()
    model_path = ""
    vocab_size = 0
    revision = None
    is_draft_model = False


class _FutureMap:
    def __init__(self):
        self.tokens = torch.zeros(POOL_ROWS, dtype=torch.int64, device="cuda")

    def stash(self, rows, payload):
        self.tokens[rows] = payload.bonus_tokens


def _make_trie(sparse_level2=False):
    gen = torch.Generator().manual_seed(0)
    root = torch.rand(CODEBOOK, generator=gen) < 0.7
    level1 = torch.rand((CODEBOOK, CODEBOOK), generator=gen) < 0.5
    level2 = torch.rand((CODEBOOK * CODEBOOK, CODEBOOK), generator=gen) < 0.5
    root[0] = level1[:, 0] = level2[:, 0] = True
    level2_sparse = None
    if sparse_level2:
        counts = level2.sum(dim=1)
        level2_sparse = _SparseLevel2(
            keys=torch.arange(CODEBOOK * CODEBOOK, dtype=torch.int16, device="cuda"),
            offsets=torch.cat([counts.new_zeros(1), counts.cumsum(0)]).to(
                device="cuda", dtype=torch.int32
            ),
            values=level2.nonzero()[:, 1].to(device="cuda", dtype=torch.int16),
            max_children=int(counts.max()),
        )
    return BeamTrieConstraint(
        config=TrieOutputHeadConfig(
            tensor_path="",
            token_start=TOKEN_START,
            codebook_size=CODEBOOK,
            num_codebooks=3,
        ),
        root_mask=root.cuda(),
        level1_masks=level1.cuda(),
        level2_masks=None if sparse_level2 else level2.cuda(),
        level2_sparse=level2_sparse,
        level_cardinalities=(int(root.sum()), int(level1.sum()), int(level2.sum())),
    )


def _setup(trie, widths, *, mega_enabled):
    pool = _ReqToTokenPool(len(widths))
    coordinator = BeamCoordinator(
        model_config=_DenseModelConfig,
        spec_algorithm=None,
        dllm_enabled=False,
        max_req_len=0,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(storage=_Storage(pool)),
        tree_cache=None,
        future_map=_FutureMap(),
        trie_constraint=trie,
    )
    if mega_enabled:
        coordinator._mega_selector = MegaBeamSelector(trie)
    reqs = []
    for row, width in enumerate(widths):
        group = BeamGroup(
            beam_width=width,
            max_new_tokens=3,
            device="cuda",
            device_history=True,
        )
        group.trie_prefix_codes = torch.empty((1, 0), dtype=torch.int64, device="cuda")
        group.prompt_len = PROMPT_LEN
        req = _Req(
            beam_group=group,
            kv=ReqKvInfo(
                req_pool_idx=row,
                kv_committed_len=PROMPT_LEN,
                kv_allocated_len=PROMPT_LEN,
            ),
            output_ids=[],
        )
        group.leader = req
        reqs.append(req)
    return coordinator, reqs


def _decode_batch(trie, widths, depths):
    coord, reqs = _setup(trie, widths, mega_enabled=False)
    entries = []
    offset = 0
    for i, (req, depth, width) in enumerate(zip(reqs, depths, widths, strict=True)):
        group = req.beam_group
        group.num_generated = depth
        group.prompt_len = PROMPT_LEN + i
        group.frontier_cum_logprobs = torch.zeros(width, device="cuda")
        if trie is None:
            group.max_new_tokens = 4
            group.device_history = False
        else:
            group.trie_prefix_codes = torch.arange(width * depth, device="cuda").view(
                width, depth
            )
        req.kv.kv_committed_len = req.kv.kv_allocated_len = group.prompt_len + depth
        coord._spawn_member_rows(group, req)
        end = offset + width - 1
        entries.append(BeamTailEntry(group, i, offset, end))
        offset = end
    batch = SimpleNamespace(
        beam_tail=BeamTail(len(reqs), entries),
        reqs=reqs,
        forward_mode=ForwardMode.DECODE,
        forward_iter=3,
    )
    return coord, batch


class _FakeLmHead(VocabParallelEmbedding):
    def __init__(self, weight: torch.Tensor):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.quant_method = None


class TestMegaDispatch(CustomTestCase):
    def test_hip_uses_default_selection_and_dtype(self):
        # ROCm exposes "cuda" device names as well, but cannot launch PTX.
        class Config(_DenseModelConfig):
            vocab_size = 256

        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(False),
            patch.object(torch.version, "hip", "6.3"),
        ):
            coordinator = BeamCoordinator(
                model_config=Config,
                spec_algorithm=None,
                dllm_enabled=False,
                max_req_len=0,
                req_to_token_pool=SimpleNamespace(device="cuda"),
                token_to_kv_pool_allocator=None,
                tree_cache=None,
                future_map=None,
            )
            self.assertIsNone(coordinator._mega_selector)
            self.assertFalse(
                asks_logits_in_lm_head_dtype(Config, runs_shared_context_attention=True)
            )


class TestMegaSelection(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA is required")

    def test_selector_shape_boundaries(self):
        trie = MegaBeamSelector(_make_trie(sparse_level2=True))
        vocab = MegaVocabBeamSelector(151936)
        group = SimpleNamespace(num_generated=1, beam_width=256)
        # Only ready groups enter a segment. A too-wide peer in the same
        # decode step should not force the entire launch to fall back.
        self.assertFalse(trie.can_select(group))
        trie._single_metadata[1] = object()
        vocab._single_ready = True
        self.assertTrue(vocab.can_select(group))
        group.beam_width = 257
        self.assertFalse(vocab.can_select(group))
        group.beam_width = 2048
        self.assertTrue(trie.can_select(group))
        group.beam_width = 2049
        self.assertFalse(trie.can_select(group))
        group.num_generated = 0
        group.beam_width = 2048
        self.assertTrue(trie.can_select(group))
        self.assertFalse(MegaVocabBeamSelector(2**20).can_select(group))
        self.assertTrue(MegaVocabBeamSelector(2**20 - 1).can_select(group))

    def test_trie_chunk_reduction_preserves_parent_order(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The compact BF16 projection fix targets SM120")

        # Four width-256 requests. Only a non-SID logit differs between
        # parents. Rounding 256 + 1 to BF16 mid-reduction gives 12 instead
        # of 13 after cancellation, reversing the normalized SID ranking.
        hidden = torch.zeros((1024, HIDDEN), dtype=torch.bfloat16, device="cuda")
        hidden[0, 0], hidden[0, 1], hidden[0, -1] = 1, 1, 1
        hidden[1, 2] = 1
        weight = hidden.new_zeros((VOCAB, HIDDEN))
        weight[0, 0], weight[0, 1], weight[0, -1] = 256, 1, -244
        weight[0, 2] = 12.5
        lm_head = _FakeLmHead(weight)
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.DECODE,
            beam_trie_levels=torch.ones(len(hidden), dtype=torch.long, device="cuda"),
        )
        maxima = torch.tensor([13.0, 12.5], device="cuda")
        expected = -torch.log(maxima.exp() + (VOCAB - 1))
        with published_topology():
            processor = LogitsProcessor(
                SimpleNamespace(vocab_size=VOCAB), skip_all_gather=True
            )
            processor.beam_trie_output_head = BeamTrieOutputHead(
                _make_trie().config, VOCAB
            )
            for mega in (False, True):
                with (
                    self.subTest(mega=mega),
                    envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega),
                ):
                    out = compute_beam_trie_logits(processor, hidden, lm_head, metadata)
                    normalizer = out.normalizer
                    if normalizer is None:
                        from sglang.kernels.ops.gemm.trie_head_projection import (
                            merge_tile_stats,
                        )

                        normalizer = merge_tile_stats(
                            out.tile_stats, pack_tile_max=False
                        )
                    scores = out.logits[:2, 0] - normalizer[:2].sum(dim=1)
                    self.assertEqual(scores.argmax().item(), 1)
                    torch.testing.assert_close(scores, expected, atol=5e-6, rtol=0)

    def test_custom_logits_processor_keeps_model_transforms(self):
        class MaskedProcessor(LogitsProcessor):
            def _get_logits(self, *args, **kwargs):
                logits = super()._get_logits(*args, **kwargs)
                logits[:, -1] = -torch.inf
                return logits

        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            published_topology(),
        ):
            processor = MaskedProcessor(
                SimpleNamespace(vocab_size=VOCAB), skip_all_gather=True
            )
            hidden = torch.zeros((2, 64), dtype=torch.bfloat16, device="cuda")
            lm_head = _FakeLmHead(hidden.new_zeros((VOCAB, 64)))
            ids = torch.zeros(2, dtype=torch.long, device="cuda")
            for trie in (False, True):
                if trie:
                    processor.beam_trie_output_head = BeamTrieOutputHead(
                        _make_trie().config, VOCAB
                    )
                out = processor(
                    ids,
                    hidden,
                    lm_head,
                    LogitsMetadata(
                        forward_mode=ForwardMode.DECODE,
                        logits_in_lm_head_dtype=not trie,
                        beam_trie_levels=ids if trie else None,
                    ),
                )
                self.assertIsNone(out.beam_normalizer)
                self.assertEqual(out.next_token_logits.shape, (2, VOCAB))
                self.assertTrue(torch.isneginf(out.next_token_logits[:, -1]).all())

    def test_staggered_vocab_decode_without_tile_stats_uses_default(self):
        coordinator, batch = _decode_batch(None, (2, 2), (1, 2))
        coordinator._mega_selector = MegaVocabBeamSelector(256)
        for req in batch.reqs:
            req.beam_group.frontier_cum_logprobs[1] = -20
        logits = torch.zeros((4, 256), device="cuda")
        logits[0, 10:12] = torch.tensor([10.0, 9.0], device="cuda")
        logits[1, 20:22] = torch.tensor([10.0, 9.0], device="cuda")
        capture = BeamLogitsCapture(leader_logits=logits[:2], tail_logits=logits[2:])
        self.assertEqual(
            coordinator._mega_select_decode(batch.beam_tail, capture, 3), set()
        )
        coordinator.select_and_relay_decode(batch, SimpleNamespace(beam=capture))
        self.assertEqual(coordinator.future_map.tokens[:4].tolist(), [10, 20, 11, 21])
        for i, req in enumerate(batch.reqs):
            (pending,) = req.beam_group.pending_orphans
            self.assertEqual(pending.old_mapping.shape, (2, i + 1))

    def test_batched_vocab_decode_groups_kv_lengths_and_routes_stops(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative decode requires SM90, SM100 or SM120")
        from sglang.kernels.ops.sampling import _single_beam_vocab

        widths, depths = (2, 3, 3), (1, 2, 1)
        coord, batch = _decode_batch(None, widths, depths)
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
        ):
            coord._mega_selector = MegaVocabBeamSelector(151936)
            # This fixture explicitly supplies tiled K1 outputs on every SM.
            coord._mega_selector._single_ready = _prepare_single_kernel(151936)
        # K1 rows are [A0 B0 C0 A1 B1 B2 C1 C2]. A1 finishes on token
        # 13 and both A survivors come from A0. B and C reverse their rows.
        groups = [r.beam_group for r in batch.reqs]
        groups[0].stop_token_ids = torch.tensor([13], device="cuda")
        for group in groups[1:]:
            group.frontier_cum_logprobs = torch.tensor([-0.2, -0.1, 0.0], device="cuda")
        logits = torch.full((8, 151936), -3, dtype=torch.bfloat16, device="cuda")
        rows = torch.arange(8, device="cuda")
        logits[rows, rows + 10] = 8
        logits[0, 101] = 7.5
        logits[3, 13] = 10
        tiles = logits.view(8, 1187, 128).float()
        maxima = tiles.amax(-1)
        sums = (tiles - maxima.unsqueeze(-1)).exp().sum(-1)
        stats = torch.stack((maxima, sums), dim=-1).view(torch.int64).squeeze(-1)
        capture = BeamLogitsCapture(
            leader_logits=logits[:3],
            tail_logits=logits[3:],
            projection_tile_stats=stats,
        )
        table = coord.req_to_token_pool.req_to_token
        before = table.clone()
        with patch.object(
            _single_beam_vocab,
            "try_select_single_vocab",
            wraps=_single_beam_vocab.try_select_single_vocab,
        ) as launch:
            handled = coord._mega_select_decode(batch.beam_tail, capture, 3)
        self.assertEqual(handled, {0, 1, 2})
        self.assertCountEqual(
            [
                (c.kwargs["kv_len"], tuple(c.kwargs["leader_rows"]))
                for c in launch.call_args_list
            ],
            [(1, (0, 2)), (2, (1,))],
        )
        expected = ([10, 101], [15, 14, 11], [17, 16, 12])
        for group, depth, tokens in zip(groups, depths, expected, strict=True):
            sel = group.last_staged_selection()
            self.assertEqual(coord.future_map.tokens[group.all_rows].tolist(), tokens)
            self.assertEqual(sel.next_tokens.tolist(), tokens)
            self.assertEqual(sel.num_finished.item(), int(group is groups[0]))
            (pending,) = group.pending_orphans
            window = slice(group.prompt_len, group.prompt_len + depth)
            old = before[group.all_rows, window]
            self.assertTrue(torch.equal(pending.old_mapping, old))
            self.assertTrue(torch.equal(pending.new_mapping, old[sel.parent_idx]))
            self.assertTrue(
                torch.equal(table[group.all_rows, window], pending.new_mapping)
            )
        first = groups[0].last_staged_selection()
        self.assertEqual(first.fin_tokens[0].item(), 13)
        self.assertEqual(first.fin_parent_idx[0].item(), 1)

    def test_large_batch_preserves_k1_rows_and_partial_fallback(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")
        from sglang.kernels.ops.sampling import _single_beam_vocab

        n, width, vocab = 10, 33, 32008
        coord, batch = _decode_batch(None, (width,) * n, (1, 2) * (n // 2))
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
        ):
            coord._mega_selector = MegaVocabBeamSelector(vocab)
        logits = torch.zeros((width * n, vocab), dtype=torch.bfloat16, device="cuda")
        rows = torch.arange(width * n, device="cuda")
        logits[rows, rows] = 8
        padded = torch.nn.functional.pad(logits.float(), (0, 120), value=-torch.inf)
        tiles = padded.view(width * n, -1, 128)
        maxima = tiles.amax(-1)
        sums = (tiles - maxima.unsqueeze(-1)).exp().sum(-1)
        capture = BeamLogitsCapture(
            leader_logits=logits[:n],
            tail_logits=logits[n:],
            projection_tile_stats=torch.stack((maxima, sums), dim=-1)
            .view(torch.int64)
            .squeeze(-1),
        )
        launch = _single_beam_vocab.try_select_single_vocab
        accepted = []

        def declining_launch(**kwargs):
            leaders = kwargs["leader_rows"]
            if len(leaders) > 4 or 8 in leaders:
                return None
            self.assertIs(kwargs["leader_logits"], capture.leader_logits)
            self.assertTrue(kwargs["native_decode"])
            accepted.extend(leaders)
            return launch(**kwargs)

        with patch.object(
            _single_beam_vocab, "try_select_single_vocab", side_effect=declining_launch
        ):
            coord.select_and_relay_decode(batch, SimpleNamespace(beam=capture))
        self.assertEqual(accepted, [0, 2, 4, 6, 1, 3, 5, 7, 9])
        for i, req in enumerate(batch.reqs):
            group = req.beam_group
            self.assertEqual(group.num_generated, 2 + i % 2)
            self.assertEqual(len(group.pending_orphans), 1)
            self.assertCountEqual(
                coord.future_map.tokens[group.all_rows].tolist(),
                [i, *range(n + i * (width - 1), n + (i + 1) * (width - 1))],
            )

    def test_prefill_skips_unready_leaders_and_preserves_relay(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")
        from sglang.kernels.ops.sampling import _single_beam_trie, _single_beam_vocab

        widths = (2, 3, 4, 5) * 3
        gen = torch.Generator(device="cuda").manual_seed(42)
        logits = torch.randn((len(widths), VOCAB), device="cuda", generator=gen)
        for trie in (_make_trie(), None):
            with (
                envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
                envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
            ):
                selector = (
                    MegaBeamSelector(trie, vocab_size=VOCAB)
                    if trie
                    else MegaVocabBeamSelector(VOCAB)
                )
            module, fn = (
                (_single_beam_trie, "try_select_single_trie")
                if trie
                else (_single_beam_vocab, "try_select_single_vocab")
            )

            def run():
                coord, reqs = _setup(trie, widths, mega_enabled=False)
                coord._num_live_groups = len(widths)
                coord._mega_selector = selector
                for i, req in enumerate(reqs):
                    req.is_retracted = i == 2
                    req.finished = lambda: False
                    if trie is None:
                        req.beam_group.device_history = False
                        if i == 0:
                            req.beam_group.max_new_tokens = 1
                batch = SimpleNamespace(
                    reqs=reqs,
                    beam_tail=None,
                    forward_iter=4,
                    forward_mode=ForwardMode.EXTEND,
                    spec_algorithm=SimpleNamespace(is_none=lambda: True),
                )
                out = LogitsProcessorOutput(next_token_logits=logits)
                capture_pre_sample_logits(batch, batch, out)
                coord.maybe_select_and_relay(
                    batch, SimpleNamespace(logits_output=out), chunked_req=reqs[5]
                )
                selected = []
                for i, req in enumerate(reqs):
                    g = req.beam_group
                    self.assertEqual(g.num_generated, int(i not in (2, 5)))
                    if g.num_generated:
                        sel = g.last_staged_selection()
                        selected.append(
                            (
                                msgspec.structs.asdict(sel),
                                g.trie_prefix_codes,
                                req.output_ids,
                            )
                        )
                return selected, coord.future_map.tokens

            with patch.object(selector, "can_fuse_prefill", return_value=False):
                expected = run()
            with patch.object(module, fn, wraps=getattr(module, fn)) as launch:
                actual = run()
            self.assertEqual(launch.call_count, 2 if trie else 3)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_batched_decode_follows_mega(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative decode requires SM90, SM100 or SM120")
        hidden = torch.empty((8 * 2048 + 1, 64), dtype=torch.bfloat16, device="cuda")
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE)

        def deferred(*, codebook=None, rows=256):
            return defer_mega_merge(
                hidden[:rows], metadata, vocab_size=151936, trie_codebook_size=codebook
            )

        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(256),
        ):
            self.assertTrue(deferred())
            self.assertTrue(deferred(codebook=8192))
            self.assertFalse(deferred(codebook=16384))
            for codebook in (None, 8192):
                self.assertTrue(deferred(codebook=codebook, rows=512))
                self.assertTrue(deferred(codebook=codebook, rows=8 * 256))
                self.assertFalse(deferred(codebook=codebook, rows=257))
                self.assertTrue(deferred(codebook=codebook, rows=9 * 256))
            with envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None):
                self.assertTrue(deferred(rows=257))
                self.assertTrue(deferred(rows=8 * 256 + 1))
                self.assertTrue(deferred(codebook=8192, rows=8 * 2048))
                self.assertTrue(deferred(codebook=8192, rows=8 * 2048 + 1))
            with envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(False):
                self.assertFalse(deferred())
                self.assertFalse(deferred(codebook=8192))
            # The existing tiled head and the native GEMM have different
            # rounding. This choice affects K1 only, not selector admission.
            self.assertEqual(
                _uses_tiled_vocab_head(151936, 8 * 256),
                torch.cuda.get_device_capability() == (12, 0),
            )
            self.assertFalse(_uses_tiled_vocab_head(151936, 9 * 256))
            self.assertFalse(_uses_tiled_vocab_head(32008, 256))
            with envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(False):
                self.assertFalse(_uses_tiled_vocab_head(151936, 256))
                self.assertFalse(
                    asks_logits_in_lm_head_dtype(
                        _DenseModelConfig, runs_shared_context_attention=False
                    )
                )
                self.assertTrue(deferred(codebook=8192))

    def test_prefill_is_independent_of_decode_calibration(self):
        from sglang.kernels.ops.sampling import _single_beam_trie

        trie = _make_trie()
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            patch(
                "sglang.srt.beam_search.mega_selection._prepare_single_kernel",
                return_value=False,
            ),
            patch.object(_single_beam_trie, "prepare_trie_prefill", return_value=True),
            patch.object(
                _single_beam_trie, "build_single_trie_metadata", return_value=object()
            ),
        ):
            selector = MegaBeamSelector(trie, vocab_size=151936)
        self.assertEqual(list(selector._single_metadata), [0])

    def test_trie_index_oom_preserves_other_depth_and_original_csr(self):
        trie = _make_trie(sparse_level2=True)
        with (
            patch(
                "sglang.srt.beam_search.mega_selection._prepare_single_kernel",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.sampling._single_beam_trie.prepare_trie_prefill",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.sampling._single_beam_trie.build_single_trie_metadata",
                side_effect=[object(), object(), torch.cuda.OutOfMemoryError()],
            ),
        ):
            selector = MegaBeamSelector(trie, vocab_size=151936)
        self.assertIsNotNone(selector._single_metadata[1])
        self.assertIsNone(selector._single_metadata.get(2))
        self.assertIs(selector._sparse_level2[2], trie.level2_sparse.values)

    def test_batched_trie_mixed_depth_and_partial_fallback(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative decode requires SM90, SM100 or SM120")
        from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats
        from sglang.kernels.ops.sampling import _single_beam_trie

        trie = _make_trie(sparse_level2=True)
        trie.level1_masks[:, 1] = True
        widths, depths = (3, 4, 5, 4), (1, 2, 1, 2)
        rows = sum(widths)
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
        ):
            selector = MegaBeamSelector(trie, vocab_size=151936)
        logits = torch.full((rows, CODEBOOK), -100.0, device="cuda")
        logits[:, 0] = 0
        logits[:, 1] = -0.5
        pairs = torch.ones((rows, 1187, 2), device="cuda")
        stats = pairs.view(torch.int64).squeeze(-1)
        cache = TrieSelectionGraphCache()

        def run(*, mega, detach=False):
            coord, batch = _decode_batch(trie, widths, depths)
            coord._mega_selector = selector if mega else None
            coord._trie_selection_graph_cache = cache if mega else None
            out = LogitsProcessorOutput(
                next_token_logits=logits,
                beam_normalizer=None
                if mega
                else merge_tile_stats(stats, pack_tile_max=False),
                beam_tile_stats=stats if mega else None,
            )
            fb = SimpleNamespace(positions=torch.zeros(rows, device="cuda"))
            capture_pre_sample_logits(batch, fb, out)
            if mega:
                self.assertIs(out.beam.projection_tile_stats, stats)
            if detach:
                out.beam.tail_logits = out.beam.tail_logits.clone()
            coord.select_and_relay_decode(batch, out)
            states = []
            for req, depth in zip(batch.reqs, depths, strict=True):
                group = req.beam_group
                self.assertEqual(group.num_generated, depth + 1)
                self.assertEqual(len(group.pending_orphans), int(depth == 1))
                (step,) = group._pending_steps
                tick, sel = step
                self.assertEqual(tick, 3)
                self.assertEqual(isinstance(sel, FinalSelect), depth == 2)
                states.append(
                    (
                        msgspec.structs.asdict(sel),
                        group.trie_prefix_codes,
                        group.pending_orphans,
                        req.output_ids,
                    )
                )
            return states, coord.req_to_token_pool.req_to_token, coord.future_map.tokens

        # The same K1 buffers change in place between launches. Keep all
        # uncommitted outputs live to expose stale normalizers or aliasing.
        comparisons = []
        for i, omitted in enumerate((None, 1, 2, "detached", "jit")):
            maxima = torch.arange(rows, device="cuda").roll(i) * 2 + 1
            pairs[..., 0].copy_(maxima[:, None])
            expected = run(mega=False)
            replays = cache.replays
            missing = {omitted: None} if omitted in (1, 2) else {}
            with (
                patch.dict(selector._single_metadata, missing),
                patch.object(
                    _single_beam_trie,
                    "_trie_module",
                    wraps=_single_beam_trie._trie_module,
                ) as module,
            ):
                if omitted == "jit":
                    module.return_value = None
                actual = run(mega=True, detach=omitted == "detached")
            count = 0 if omitted is None else 2 if missing else 4
            self.assertEqual(cache.replays - replays, count, omitted)
            comparisons.append((actual, expected))
        for actual, expected in comparisons:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_trie_graph_replay_preserves_pending_state_per_group(self):
        # Without K1 tile stats both configurations use the original graph.
        # Move an eager-only request from last to first before any commit.
        widths = (8, 16, 8, 12)
        n = len(widths)
        trie = _make_trie(sparse_level2=True)

        def run(mega, cache):
            gen = torch.Generator(device="cuda").manual_seed(42)
            coord, reqs = _setup(trie, widths * 2, mega_enabled=mega)
            coord._trie_selection_graph_cache = cache
            for k in range(2):
                base = 3 * k
                active = reqs[k * n : (k + 1) * n]
                if k:
                    active.reverse()
                pre = torch.randn((n, VOCAB), generator=gen, device="cuda")
                prefill = SimpleNamespace(beam=BeamLogitsCapture(leader_logits=pre))
                entries, offset = [], 0
                for i, req in enumerate(active):
                    group = req.beam_group
                    if group.beam_width == 12:
                        group.stop_token_ids = torch.tensor([0], device="cuda")
                    group.prompt_len = PROMPT_LEN + i
                    req.kv.kv_committed_len = req.kv.kv_allocated_len = group.prompt_len
                    coord.select_leader_prefill(req, i, prefill, tick=base)
                    end = offset + group.beam_width - 1
                    entries.append(BeamTailEntry(group, i, offset, end))
                    offset = end
                for depth in (1, 2):
                    for req in active:
                        req.kv.kv_committed_len = req.beam_group.prompt_len + depth
                    batch = SimpleNamespace(
                        beam_tail=BeamTail(n, entries), forward_iter=base + depth
                    )
                    full = torch.randn(
                        (sum(widths), VOCAB), generator=gen, device="cuda"
                    )
                    start = trie.config.token_start_for_depth(depth)
                    logits = full[:, start : start + CODEBOOK].contiguous()
                    maxima = full.amax(dim=1)
                    norm = torch.stack((maxima, full.logsumexp(dim=1) - maxima), dim=1)
                    capture = BeamLogitsCapture(
                        leader_logits=logits[:n],
                        tail_logits=logits[n:],
                        leader_normalizer=norm[:n],
                        tail_normalizer=norm[n:],
                    )
                    coord.select_and_relay_decode(batch, SimpleNamespace(beam=capture))

            states = []
            for req in reqs:
                group = req.beam_group
                self.assertEqual(len(group.pending_orphans), 1)
                self.assertIsInstance(group.last_staged_selection(), FinalSelect)
                steps = [
                    (tick, msgspec.structs.asdict(sel))
                    for tick, sel in group._pending_steps
                ]
                states.append(
                    (
                        steps,
                        group.trie_prefix_codes,
                        group.pending_orphans,
                        req.output_ids,
                    )
                )
            return states, coord.req_to_token_pool.req_to_token, coord.future_map.tokens

        for mega in (False, True):
            with self.subTest(mega=mega):
                cache = TrieSelectionGraphCache()
                eager = run(mega, None)
                with patch(
                    "sglang.srt.beam_search.coordinator.remap_kv_mapping",
                    wraps=remap_kv_mapping,
                ) as remap:
                    actual = run(mega, cache)
                self.assertEqual(remap.call_count, 2 * n)
                self.assertEqual((cache.captures, cache.replays), (4, 12))
                torch.testing.assert_close(actual, eager, atol=0, rtol=0)

    def _run_pipeline(
        self,
        trie,
        processor,
        lm_head,
        prefill_h,
        decode_h,
        *,
        mega: bool,
        project_fn=None,
    ):
        with envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega):
            coordinator, reqs = _setup(trie, MIXED_WIDTHS, mega_enabled=mega)
            # FP32 prefill matmul avoids quantized BF16 logit ties whose torch.topk
            # order varies across GPU architectures, keeping all 3 steps aligned.
            pre_logits = torch.matmul(prefill_h.float(), lm_head.weight.float().T)
            batch_pre = SimpleNamespace(
                beam_tail=None, forward_mode=ForwardMode.EXTEND, reqs=reqs
            )
            fb_pre = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                positions=torch.zeros(len(reqs), device="cuda"),
            )
            out_pre = LogitsProcessorOutput(next_token_logits=pre_logits)
            capture_pre_sample_logits(batch_pre, fb_pre, out_pre)
            for pos, req in enumerate(reqs):
                coordinator.select_leader_prefill(req, pos, out_pre, tick=0)

            total_decode_rows = sum(MIXED_WIDTHS)
            for tick in (1, 2):
                entries, start = [], 0
                row_levels = []
                for i, req in enumerate(reqs):
                    req.kv.kv_committed_len = PROMPT_LEN + tick
                    members = req.beam_group.beam_width - 1
                    entries.append(
                        BeamTailEntry(req.beam_group, i, start, start + members)
                    )
                    start += members
                    row_levels.append(req.beam_group.num_generated)
                for entry in entries:
                    row_levels.extend(
                        [entry.group.num_generated] * (entry.end - entry.start)
                    )

                depths = async_h2d(
                    row_levels, dtype=torch.int64, device=torch.device("cuda")
                )
                if project_fn is not None:
                    head_out = processor.beam_trie_output_head.project_mixed(
                        decode_h[tick - 1],
                        lm_head.weight,
                        depths,
                        project_fn,
                        lambda z: z,
                        use_grouped_projection=False,
                    )
                    logits_f = head_out.logits.float()
                    norm_f = head_out.normalizer
                else:
                    head_out = compute_beam_trie_logits(
                        processor,
                        decode_h[tick - 1],
                        lm_head,
                        LogitsMetadata(
                            forward_mode=ForwardMode.DECODE,
                            beam_trie_levels=depths,
                        ),
                    )
                    logits_f = head_out.logits
                    norm_f = head_out.normalizer
                out_dec = LogitsProcessorOutput(
                    next_token_logits=logits_f,
                    beam_normalizer=norm_f,
                    beam_tile_stats=head_out.tile_stats,
                )
                batch_dec = SimpleNamespace(
                    beam_tail=BeamTail(num_base_rows=len(reqs), entries=entries),
                    forward_mode=ForwardMode.DECODE,
                    reqs=reqs,
                    forward_iter=tick,
                )
                fb_dec = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    positions=torch.zeros(total_decode_rows, device="cuda"),
                )
                capture_pre_sample_logits(batch_dec, fb_dec, out_dec)
                coordinator.select_and_relay_decode(batch_dec, out_dec)
            return coordinator, reqs

    def _assert_same_ranked_beams(
        self,
        tok_ref: torch.Tensor,
        par_ref: torch.Tensor,
        scr_ref: torch.Tensor,
        tok_mega: torch.Tensor,
        par_mega: torch.Tensor,
        scr_mega: torch.Tensor,
    ) -> None:
        self.assertTrue(torch.allclose(scr_ref, scr_mega, atol=1e-5, rtol=0))

        # torch.topk has architecture-dependent tie order on equal BF16 logits, whereas
        # CuTe-DSL breaks equal scores deterministically by lowest (parent, token).
        def by_parent_token(parents, tokens):
            by_token = tokens.argsort(stable=True)
            return by_token[parents[by_token].argsort(stable=True)]

        ord_ref = by_parent_token(par_ref, tok_ref)
        ord_mega = by_parent_token(par_mega, tok_mega)
        torch.testing.assert_close(
            scr_ref[ord_ref], scr_mega[ord_mega], rtol=0, atol=1e-5
        )
        self.assertTrue(torch.equal(tok_ref[ord_ref], tok_mega[ord_mega]))
        self.assertTrue(torch.equal(par_ref[ord_ref], par_mega[ord_mega]))

    def test_two_stage_pipeline_matches_default_on_dense_and_sparse_tries(self):
        from quack.gemm_interface import gemm_out

        def _quack_project(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = h.new_empty((h.shape[0], w.shape[0]))
            gemm_out(
                h,
                w.T,
                out,
                tuned=False,
                split_k=None,
                dynamic_scheduler=True,
            )
            return out

        gen = torch.Generator(device="cuda").manual_seed(42)
        weight = (
            torch.randn(
                (VOCAB, HIDDEN), generator=gen, device="cuda", dtype=torch.bfloat16
            )
            * 0.05
        )
        lm_head = _FakeLmHead(weight)

        for sparse_l2 in (False, True):
            trie = _make_trie(sparse_level2=sparse_l2)
            head = BeamTrieOutputHead(trie.config, VOCAB)
            with published_topology():
                processor = LogitsProcessor(
                    SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=None),
                    skip_all_gather=True,
                )
            processor.beam_trie_output_head = head

            total_decode_rows = sum(MIXED_WIDTHS)
            prefill_h = torch.randn(
                (len(MIXED_WIDTHS), HIDDEN),
                generator=gen,
                device="cuda",
                dtype=torch.bfloat16,
            )
            decode_h = [
                torch.randn(
                    (total_decode_rows, HIDDEN),
                    generator=gen,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                for _ in range(2)
            ]

            coord_mega, reqs_mega = self._run_pipeline(
                trie, processor, lm_head, prefill_h, decode_h, mega=True
            )
            coord_qref, reqs_qref = self._run_pipeline(
                trie,
                processor,
                lm_head,
                prefill_h,
                decode_h,
                mega=False,
                project_fn=_quack_project,
            )
            coord_cublas, reqs_cublas = self._run_pipeline(
                trie, processor, lm_head, prefill_h, decode_h, mega=False
            )

            # Bit-exact token/parent/KV/relay parity against default coordinator
            # fed the same QuACK BF16 GEMM rounding, plus < 1e-5 LSE accumulation tolerance.
            self.assertTrue(
                torch.equal(
                    coord_qref.req_to_token_pool.req_to_token,
                    coord_mega.req_to_token_pool.req_to_token,
                )
            )
            for r_q, r_m, r_c in zip(reqs_qref, reqs_mega, reqs_cublas):
                g_q, g_m, g_c = r_q.beam_group, r_m.beam_group, r_c.beam_group
                self.assertEqual(len(g_q._pending_steps), len(g_m._pending_steps))
                for (_, sel_q), (_, sel_m), (_, sel_c) in zip(
                    g_q._pending_steps, g_m._pending_steps, g_c._pending_steps
                ):
                    if isinstance(sel_q, FinalSelect):
                        self._assert_same_ranked_beams(
                            sel_q.tokens,
                            sel_q.parent_idx,
                            sel_q.cum_logprobs,
                            sel_m.tokens,
                            sel_m.parent_idx,
                            sel_m.cum_logprobs,
                        )
                        self.assertTrue(
                            torch.allclose(
                                sel_c.cum_logprobs,
                                sel_m.cum_logprobs,
                                atol=2e-2,
                                rtol=1e-2,
                            )
                        )
                    else:
                        self._assert_same_ranked_beams(
                            sel_q.next_tokens,
                            sel_q.parent_idx,
                            sel_q.new_cum_logprobs,
                            sel_m.next_tokens,
                            sel_m.parent_idx,
                            sel_m.new_cum_logprobs,
                        )
                self.assertTrue(
                    torch.equal(
                        coord_qref.future_map.tokens[g_q.all_rows].sort().values,
                        coord_mega.future_map.tokens[g_m.all_rows].sort().values,
                    )
                )

    def test_launch_half_never_syncs_host_with_mega_enabled(self):
        trie = _make_trie(sparse_level2=True)
        head = BeamTrieOutputHead(trie.config, VOCAB)
        with published_topology():
            processor = LogitsProcessor(
                SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=None),
                skip_all_gather=True,
            )
        processor.beam_trie_output_head = head
        gen = torch.Generator(device="cuda").manual_seed(7)
        weight = (
            torch.randn(
                (VOCAB, HIDDEN), generator=gen, device="cuda", dtype=torch.bfloat16
            )
            * 0.05
        )
        lm_head = _FakeLmHead(weight)
        prefill_h = torch.randn(
            (len(MIXED_WIDTHS), HIDDEN),
            generator=gen,
            device="cuda",
            dtype=torch.bfloat16,
        )
        decode_h = [
            torch.randn(
                (sum(MIXED_WIDTHS), HIDDEN),
                generator=gen,
                device="cuda",
                dtype=torch.bfloat16,
            )
            for _ in range(2)
        ]

        # Warm up CuTe-DSL JIT caches before enabling sync-debug mode.
        self._run_pipeline(trie, processor, lm_head, prefill_h, decode_h, mega=True)
        torch.cuda.synchronize()

        torch.cuda.set_sync_debug_mode("error")
        try:
            _, reqs = self._run_pipeline(
                trie, processor, lm_head, prefill_h, decode_h, mega=True
            )
        finally:
            torch.cuda.set_sync_debug_mode("default")

        for req in reqs:
            self.assertEqual(req.beam_group.num_generated, 3)
            self.assertEqual(len(req.beam_group._pending_steps), 3)

    def test_non_trie_native_decode_matches_default(self):
        from quack.gemm_interface import gemm_out

        def _quack_project(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = h.new_empty((h.shape[0], w.shape[0]))
            gemm_out(h, w.T, out, tuned=False, split_k=None, dynamic_scheduler=True)
            return out

        gen = torch.Generator(device="cuda").manual_seed(99)
        weight = (
            torch.randn(
                (VOCAB, HIDDEN), generator=gen, device="cuda", dtype=torch.bfloat16
            )
            * 0.05
        )
        lm_head = _FakeLmHead(weight)
        with published_topology():
            processor = LogitsProcessor(
                SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=None),
                skip_all_gather=True,
            )
        prefill_h = torch.randn(
            (len(MIXED_WIDTHS), HIDDEN),
            generator=gen,
            device="cuda",
            dtype=torch.bfloat16,
        )
        decode_h = [
            torch.randn(
                (sum(MIXED_WIDTHS), HIDDEN),
                generator=gen,
                device="cuda",
                dtype=torch.bfloat16,
            )
            for _ in range(2)
        ]

        def _run_vocab(mega: bool):
            with (
                envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega),
                envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            ):
                pool = _ReqToTokenPool(len(MIXED_WIDTHS))

                class _VocabCfg:
                    hf_config = SimpleNamespace()
                    model_path = ""
                    vocab_size = VOCAB
                    revision = None
                    is_draft_model = False

                cfg = _VocabCfg()
                coordinator = BeamCoordinator(
                    model_config=cfg,
                    spec_algorithm=None,
                    dllm_enabled=False,
                    max_req_len=0,
                    req_to_token_pool=pool,
                    token_to_kv_pool_allocator=SimpleNamespace(storage=_Storage(pool)),
                    tree_cache=None,
                    future_map=_FutureMap(),
                    trie_constraint=None,
                )
                if mega:
                    self.assertIsInstance(
                        coordinator._mega_selector, MegaVocabBeamSelector
                    )
                reqs = []
                for row, width in enumerate(MIXED_WIDTHS):
                    stops = (5, 42, 300) if row % 2 == 0 else ()
                    group = BeamGroup(
                        beam_width=width,
                        stop_token_ids=stops,
                        max_new_tokens=3,
                        device="cuda",
                        device_history=False,
                    )
                    group.prompt_len = PROMPT_LEN
                    req = _Req(
                        beam_group=group,
                        kv=ReqKvInfo(
                            req_pool_idx=row,
                            kv_committed_len=PROMPT_LEN,
                            kv_allocated_len=PROMPT_LEN,
                        ),
                        output_ids=[],
                        to_finish=None,
                    )
                    group.leader = req
                    reqs.append(req)

                # Later hidden states are indexed by beam position. Give the
                # prefill frontier distinct scores so arbitrary BF16 tie order
                # cannot assign different token histories to the same row.
                pre_logits = _quack_project(prefill_h, lm_head.weight).float()
                k = 2 * max(MIXED_WIDTHS)
                top = pre_logits.topk(k, dim=1)
                bonus = torch.arange(k, 0, -1, device="cuda") * 1e-3
                pre_logits.scatter_(1, top.indices, top.values + bonus)
                batch_pre = SimpleNamespace(
                    beam_tail=None, forward_mode=ForwardMode.EXTEND, reqs=reqs
                )
                fb_pre = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    positions=torch.zeros(len(reqs), device="cuda"),
                )
                out_pre = LogitsProcessorOutput(next_token_logits=pre_logits)
                capture_pre_sample_logits(batch_pre, fb_pre, out_pre)
                for pos, req in enumerate(reqs):
                    coordinator.select_leader_prefill(req, pos, out_pre, tick=0)

                total_decode_rows = sum(MIXED_WIDTHS)
                for tick in (1, 2):
                    entries, start = [], 0
                    for i, req in enumerate(reqs):
                        req.kv.kv_committed_len = PROMPT_LEN + tick
                        members = req.beam_group.beam_width - 1
                        entries.append(
                            BeamTailEntry(req.beam_group, i, start, start + members)
                        )
                        start += members

                    dummy_ids = torch.zeros(
                        total_decode_rows, dtype=torch.int64, device="cuda"
                    )
                    # Compare both selectors on the same model projection.
                    # The native and CuTe GEMMs can round differently.
                    out_dec = processor(
                        dummy_ids,
                        decode_h[tick - 1],
                        lm_head,
                        LogitsMetadata(
                            forward_mode=ForwardMode.DECODE,
                            logits_in_lm_head_dtype=True,
                            next_token_logits_buffer=None,
                        ),
                    )
                    self.assertIsNone(out_dec.beam_normalizer)
                    self.assertIsNone(out_dec.beam_tile_stats)
                    batch_dec = SimpleNamespace(
                        beam_tail=BeamTail(num_base_rows=len(reqs), entries=entries),
                        forward_mode=ForwardMode.DECODE,
                        reqs=reqs,
                        forward_iter=tick,
                    )
                    fb_dec = SimpleNamespace(
                        forward_mode=ForwardMode.DECODE,
                        positions=torch.zeros(total_decode_rows, device="cuda"),
                    )
                    capture_pre_sample_logits(batch_dec, fb_dec, out_dec)
                    coordinator.select_and_relay_decode(batch_dec, out_dec)

                for req in reqs:
                    req.beam_group.commit_pending()
                return coordinator, reqs

        from sglang.kernels.ops.sampling import _single_beam_vocab

        with patch.object(
            _single_beam_vocab,
            "try_select_single_vocab",
            wraps=_single_beam_vocab.try_select_single_vocab,
        ) as launch:
            coord_mega, reqs_mega = _run_vocab(mega=True)
        if torch.cuda.get_device_capability() in ((9, 0), (10, 0), (12, 0)):
            # Mixed batches still use the native selector for small top-k.
            self.assertEqual(
                [
                    c.kwargs["beam_widths"]
                    for c in launch.call_args_list
                    if c.kwargs.get("native_decode")
                ],
                [[100, 64], [100, 64]],
            )
        coord_ref, reqs_ref = _run_vocab(mega=False)

        self.assertTrue(
            torch.equal(
                coord_ref.req_to_token_pool.req_to_token,
                coord_mega.req_to_token_pool.req_to_token,
            )
        )
        for r_ref, r_mega in zip(reqs_ref, reqs_mega):
            res_ref = r_ref.beam_group.finalize()
            res_mega = r_mega.beam_group.finalize()
            self.assertEqual(len(res_ref), len(res_mega))
            # Top-1 beam and every non-tied beam sequence must agree; BF16 logit ties
            # on the final step have identical scores up to online-LSE ULP (< 1e-5).
            self.assertEqual(res_ref[0].tokens, res_mega[0].tokens)
            self.assertEqual(
                [b.matched_token for b in res_ref], [b.matched_token for b in res_mega]
            )
            for i, (b_ref, b_mega) in enumerate(zip(res_ref, res_mega, strict=True)):
                if all(
                    abs(b_ref.cum_logprob - res_ref[j].cum_logprob) > 2e-5
                    for j in (i - 1, i + 1)
                    if 0 <= j < len(res_ref)
                ):
                    self.assertEqual(b_ref.tokens, b_mega.tokens)
                self.assertAlmostEqual(
                    b_ref.cum_logprob, b_mega.cum_logprob, delta=1e-5
                )

    def test_logits_processor_forward_default_and_fp32_output_semantics(self):
        """LogitsProcessor.forward must handle real LogitsMetadata across default non-beam,
        non-trie beam (mega off/on), and enable_lm_head_output_fp32 without losing FP32
        sub-BF16 precision."""
        rows, vocab, hidden = 4, 256, 64
        dummy_ids = torch.zeros(rows, dtype=torch.int64, device="cuda")

        # Construct BF16 hidden_states and weight whose exact FP32 dot products differ
        # between token 11 (`1.0 + 2^-9`) and token 10 (`1.0`), which round to identical
        # BF16 `1.0` (`round_bf16_f32` ties `10 == 11`, whereas FP32 ranks `11 > 10`).
        hidden_states = torch.zeros((rows, hidden), dtype=torch.bfloat16, device="cuda")
        hidden_states[:, 0] = 1.0
        hidden_states[:, 1] = 2.0**-9

        weight = torch.zeros((vocab, hidden), dtype=torch.bfloat16, device="cuda")
        weight[10, 0] = 1.0
        weight[11, 0] = 1.0
        weight[11, 1] = 1.0
        lm_head = _FakeLmHead(weight)

        # 1. Default non-beam forward (`logits_in_lm_head_dtype=False`, mega off & on)
        for mega in (False, True):
            with (
                envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega),
                published_topology(),
            ):
                proc = LogitsProcessor(
                    SimpleNamespace(vocab_size=vocab, final_logit_softcapping=None),
                    skip_all_gather=True,
                )
                out = proc(
                    dummy_ids,
                    hidden_states,
                    lm_head,
                    LogitsMetadata(forward_mode=ForwardMode.DECODE),
                )
                self.assertEqual(out.next_token_logits.dtype, torch.float32)
                self.assertIsNone(out.beam_normalizer)

        # 2. Non-trie beam forward (`logits_in_lm_head_dtype=True`): mega off vs on
        for mega in (False, True):
            with (
                envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega),
                published_topology(),
            ):
                proc = LogitsProcessor(
                    SimpleNamespace(vocab_size=vocab, final_logit_softcapping=None),
                    skip_all_gather=True,
                )
                buf = torch.empty((rows, vocab), dtype=torch.float32, device="cuda")
                out = proc(
                    dummy_ids,
                    hidden_states,
                    lm_head,
                    LogitsMetadata(
                        forward_mode=ForwardMode.DECODE,
                        logits_in_lm_head_dtype=True,
                        next_token_logits_buffer=buf,
                    ),
                )
                self.assertEqual(out.next_token_logits.dtype, torch.bfloat16)
                self.assertIsNone(out.beam_normalizer)
                # A 256-column head uses the ordinary projection even
                # when the cooperative selector is enabled.
                self.assertIsNone(out.beam_tile_stats)

        # 3. `enable_lm_head_output_fp32=True`: must bypass BF16-rounding fused Stage-1
        # and preserve exact FP32 dot-product ordering (`token 11 > token 10`) in beam selection!
        def _run_fp32_out_step(mega: bool):
            with (
                envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega),
                published_topology(),
            ):
                proc = LogitsProcessor(
                    SimpleNamespace(
                        vocab_size=vocab,
                        final_logit_softcapping=None,
                        enable_lm_head_output_fp32=True,
                    ),
                    skip_all_gather=True,
                )
                out = proc(
                    dummy_ids,
                    hidden_states,
                    lm_head,
                    LogitsMetadata(
                        forward_mode=ForwardMode.DECODE,
                        logits_in_lm_head_dtype=True,
                    ),
                )
                self.assertEqual(out.next_token_logits.dtype, torch.float32)
                self.assertIsNone(out.beam_normalizer)

                pool = _ReqToTokenPool(1)

                class _Fp32VocabCfg:
                    hf_config = SimpleNamespace()
                    model_path = ""
                    vocab_size = vocab
                    revision = None
                    is_draft_model = False

                cfg = _Fp32VocabCfg()
                coord = BeamCoordinator(
                    model_config=cfg,
                    spec_algorithm=None,
                    dllm_enabled=False,
                    max_req_len=0,
                    req_to_token_pool=pool,
                    token_to_kv_pool_allocator=SimpleNamespace(storage=_Storage(pool)),
                    tree_cache=None,
                    future_map=_FutureMap(),
                    trie_constraint=None,
                )
                group = BeamGroup(
                    beam_width=rows,
                    stop_token_ids=(),
                    max_new_tokens=3,
                    device="cuda",
                    device_history=False,
                )
                group.prompt_len = PROMPT_LEN
                group.num_generated = 1
                group.frontier_cum_logprobs = torch.tensor(
                    [-0.4, -0.3, -0.2, -0.1], dtype=torch.float32, device="cuda"
                )
                req = _Req(
                    beam_group=group,
                    kv=ReqKvInfo(
                        req_pool_idx=0,
                        kv_committed_len=PROMPT_LEN + 1,
                        kv_allocated_len=PROMPT_LEN + 1,
                    ),
                    output_ids=[0],
                    to_finish=None,
                )
                group.leader = req
                coord._spawn_member_rows(group, req)
                entries = [BeamTailEntry(group, 0, 0, rows - 1)]
                batch_dec = SimpleNamespace(
                    beam_tail=BeamTail(num_base_rows=1, entries=entries),
                    forward_mode=ForwardMode.DECODE,
                    reqs=[req],
                    forward_iter=1,
                )
                fb_dec = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    positions=torch.zeros(rows, device="cuda"),
                )
                capture_pre_sample_logits(batch_dec, fb_dec, out)
                coord.select_and_relay_decode(batch_dec, out)
                _, sel = group._pending_steps[-1]
                return sel.next_tokens, sel.parent_idx

        tok_ref, par_ref = _run_fp32_out_step(mega=False)
        tok_mega, par_mega = _run_fp32_out_step(mega=True)
        # Parent 3 has highest cum_logprob (-0.1), and token 11 strictly beats token 10 in FP32.
        self.assertEqual(int(tok_ref[0].item()), 11)
        self.assertEqual(int(par_ref[0].item()), 3)
        self.assertTrue(torch.equal(tok_ref, tok_mega))
        self.assertTrue(torch.equal(par_ref, par_mega))


if __name__ == "__main__":
    unittest.main(verbosity=3)
