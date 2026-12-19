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
"""Exercise Mega beam selection from LM-head projection through coordinator relay."""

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

    is_retracted = False

    def finished(self):
        return False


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
    vocab_size = VOCAB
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
    # Replace only model discovery and catalog I/O. Construct selectors
    # through the production coordinator, including calibration and indexing.
    with (
        envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega_enabled),
        patch(
            "sglang.srt.beam_search.coordinator.get_beam_trie_config",
            return_value=trie.config if trie is not None else None,
        ),
        patch.object(BeamTrieConstraint, "load", return_value=trie),
    ):
        coordinator = BeamCoordinator(
            model_config=_DenseModelConfig,
            spec_algorithm=None,
            dllm_enabled=False,
            max_req_len=0,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=SimpleNamespace(storage=_Storage(pool)),
            tree_cache=None,
            future_map=_FutureMap(),
        )
    coordinator._num_live_groups = len(widths)
    reqs = []
    for row, width in enumerate(widths):
        group = BeamGroup(
            beam_width=width,
            max_new_tokens=3,
            device="cuda",
            device_history=trie is not None,
        )
        if trie is not None:
            group.trie_prefix_codes = torch.empty(
                (1, 0), dtype=torch.int64, device="cuda"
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
            relays=[],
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
        else:
            group.trie_prefix_codes = (
                torch.arange(width * depth, device="cuda").view(width, depth) % CODEBOOK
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


def _selection_bits(selection):
    fields = msgspec.structs.asdict(selection)
    for key, value in fields.items():
        if value.dtype == torch.float32:
            fields[key] = value.view(torch.int32)
    return fields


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
            envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(True),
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
            with envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(False):
                self.assertFalse(
                    asks_logits_in_lm_head_dtype(
                        Config, runs_shared_context_attention=True
                    )
                )


class TestMegaSelection(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA is required")

    def test_fast_vocab_and_mega_dispatch(self):
        for mega in (False, True):
            for fast in (False, True):
                with (
                    self.subTest(mega=mega, fast=fast),
                    envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega),
                    envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(fast),
                ):
                    coord, _ = _setup(None, [64], mega_enabled=mega)
                    self.assertEqual(coord._mega_selector is not None, mega and fast)
                    self.assertEqual(
                        asks_logits_in_lm_head_dtype(
                            _DenseModelConfig, runs_shared_context_attention=True
                        ),
                        fast,
                    )

    def test_fast_vocab_opt_out_preserves_original_prefill_and_decode(self):
        # At 2**27 the FP32 spacing is 16. The original logsumexp rounds
        # before subtraction, while the shifted fast path returns -log(V).
        width = 64
        logits = torch.full((width, VOCAB), 2.0**27, device="cuda")
        expected = logits[:, 0] - torch.logsumexp(logits, dim=-1)
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(False),
        ):
            coord, reqs = _setup(None, [width], mega_enabled=True)
            group = reqs[0].beam_group
            self.assertIsNone(coord._mega_selector)
            for tick, mode in enumerate((ForwardMode.EXTEND, ForwardMode.DECODE)):
                reqs[0].kv.kv_committed_len = PROMPT_LEN + tick
                batch = SimpleNamespace(
                    reqs=reqs,
                    beam_tail=(
                        BeamTail(1, [BeamTailEntry(group, 0, 0, width - 1)])
                        if tick
                        else None
                    ),
                    forward_mode=mode,
                    forward_iter=tick,
                    spec_algorithm=SimpleNamespace(is_none=lambda: True),
                )
                out = LogitsProcessorOutput(
                    next_token_logits=logits if tick else logits[:1]
                )
                forward = SimpleNamespace(
                    forward_mode=mode,
                    positions=torch.arange(len(out.next_token_logits), device="cuda"),
                )
                capture_pre_sample_logits(batch, forward, out)
                coord.maybe_select_and_relay(batch, SimpleNamespace(logits_output=out))
                self.assertEqual(group.num_generated, tick + 1)
                self.assertTrue(
                    torch.equal(group.frontier_cum_logprobs, expected * (tick + 1))
                )

    def test_selector_shape_boundaries(self):
        trie = MegaBeamSelector(_make_trie(sparse_level2=True))
        vocab = MegaVocabBeamSelector(151936)
        group = SimpleNamespace(num_generated=1, beam_width=256)
        # Only ready groups enter a segment. A too-wide peer in the same
        # decode step should not force the entire launch to fall back.
        self.assertFalse(trie.can_select(group))
        trie._single_metadata[1] = object()
        vocab._native_dtypes.add(torch.float32)
        self.assertTrue(vocab.can_select(group))
        for depth in (0, 1):
            small = SimpleNamespace(num_generated=depth, beam_width=32)
            self.assertFalse(trie.can_select(small))
            self.assertFalse(vocab.can_select(small))
        group.beam_width = 257
        self.assertFalse(vocab.can_select(group))
        group.beam_width = 2048
        self.assertTrue(trie.can_select(group))
        group.beam_width = 2049
        self.assertFalse(trie.can_select(group))
        group.num_generated = 0
        group.beam_width = 2048
        self.assertFalse(trie.can_select(group))
        trie._single_metadata[0] = object()
        self.assertTrue(trie.can_select(group))
        group.stop_token_ids = torch.empty(0, dtype=torch.int64, device="cuda")
        group.next_step_is_final = lambda: False
        vocab._prefill_ready = True
        self.assertTrue(vocab.can_fuse_prefill(group))
        group.stop_token_ids = torch.tensor([9], device="cuda")
        self.assertFalse(vocab.can_fuse_prefill(group))
        group.beam_width = 1024
        self.assertTrue(vocab.can_fuse_prefill(group))

    def test_trie_projection_preserves_parent_order(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The compact BF16 projection fix targets SM120")

        from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats
        from sglang.kernels.ops.sampling._single_beam import (
            get_reduction_mode,
            num_tiles,
        )

        # Four width-256 requests. Only a non-SID logit differs between
        # parents. Rounding 256 + 1 to BF16 mid-reduction gives 12 instead
        # of 13 after cancellation, reversing the normalized SID ranking.
        hidden = torch.zeros((1024, HIDDEN), dtype=torch.bfloat16, device="cuda")
        self.assertIsNotNone(
            get_reduction_mode(
                hidden.device, pack_tile_max=False, n_tiles=num_tiles(VOCAB)
            )
        )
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
        normalizers = []
        with (
            published_topology(),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(256),
        ):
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
                    if mega:
                        self.assertIsNone(out.normalizer)
                        self.assertIsNotNone(out.tile_stats)
                        normalizer = merge_tile_stats(
                            out.tile_stats, pack_tile_max=False
                        )
                    else:
                        self.assertIsNone(out.tile_stats)
                        self.assertIsNotNone(out.normalizer)
                        normalizer = out.normalizer
                    normalizers.append(normalizer)
                    scores = out.logits[:2, 0] - normalizer[:2].sum(dim=1)
                    self.assertEqual(scores.argmax().item(), 1)
                    torch.testing.assert_close(scores, expected, atol=5e-6, rtol=0)
        # The online LSE sums columns in a different order. The projected
        # maxima and chosen parent must still match exactly.
        torch.testing.assert_close(
            normalizers[0][:, 0], normalizers[1][:, 0], atol=0, rtol=0
        )
        torch.testing.assert_close(*normalizers, atol=5e-6, rtol=0)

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

        widths, depths = (33, 33, 33), (1, 2, 1)
        coord, batch = _decode_batch(None, widths, depths)
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
        ):
            coord._mega_selector = MegaVocabBeamSelector(151936)
        # K1 rows are [A0 B0 C0 A1 ... A32 B1 ... B32 C1 ... C32].
        # A1 finishes on token 13 and A0 supplies two survivors. B and C
        # reverse their rows, testing the disjoint KV remaps.
        groups = [r.beam_group for r in batch.reqs]
        groups[0].stop_token_ids = torch.tensor([13], device="cuda")
        groups[0].frontier_cum_logprobs[2:] = -1.0
        for group in groups[1:]:
            group.frontier_cum_logprobs = torch.linspace(-1.0, 0.0, 33, device="cuda")
        logits = torch.full((99, 151936), -3, dtype=torch.bfloat16, device="cuda")
        rows = torch.arange(99, device="cuda")
        logits[rows, rows + 10] = 8
        logits[0, 201] = 7.5
        logits[3, 13] = 10
        capture = BeamLogitsCapture(leader_logits=logits[:3], tail_logits=logits[3:])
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
        expected = (
            [10, 201, *range(14, 45)],
            [*range(76, 44, -1), 11],
            [*range(108, 76, -1), 12],
        )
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

    def test_native_decode_uses_actual_shared_context_dtype(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")
        from sglang.srt.beam_search.mega_selection import decode_layout

        width, vocab = 64, 32000
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(width),
        ):
            selector = MegaVocabBeamSelector(vocab)
        # Metadata can be absent even when shared context was requested.
        for dtype in (torch.float32, torch.bfloat16):
            logits = torch.zeros((width, vocab), device="cuda", dtype=dtype)
            capture = BeamLogitsCapture(
                leader_logits=logits[:1], tail_logits=logits[1:]
            )
            self.assertIs(decode_layout(selector, capture), True)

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
        # ParallelLMHead pads the output to 64 columns. A logical slice
        # keeps the physical stride, and padding must never win a token.
        padded = torch.full(
            (width * n, 32064), 100, dtype=torch.bfloat16, device="cuda"
        )
        logits = padded[:, :vocab].zero_()
        rows = torch.arange(width * n, device="cuda")
        logits[rows, rows] = 8
        capture = BeamLogitsCapture(leader_logits=logits[:n], tail_logits=logits[n:])
        # Detached K1 views cannot be repaired by splitting the batch.
        detached = BeamLogitsCapture(
            leader_logits=capture.leader_logits,
            tail_logits=padded[n:].clone()[:, :vocab],
        )
        table = coord.req_to_token_pool.req_to_token
        before = table.clone()
        with patch.object(
            coord._mega_selector, "try_select", wraps=coord._mega_selector.try_select
        ) as attempt:
            self.assertEqual(
                coord._mega_select_decode(batch.beam_tail, detached, 3), set()
            )
            attempt.assert_not_called()
        self.assertTrue(torch.equal(table, before))

        launch = _single_beam_vocab.try_select_single_vocab
        accepted = []

        def declining_launch(**kwargs):
            leaders = kwargs["leader_rows"]
            if len(leaders) > 4 or 8 in leaders:
                return None
            self.assertIs(kwargs["leader_logits"], capture.leader_logits)
            self.assertTrue(kwargs["native_decode"])
            result = launch(**kwargs)
            if result is not None:
                accepted.extend(leaders)
            return result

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
        for trie in (_make_trie(), None):
            with self.subTest(trie=trie is not None):
                self._check_prefill_relay(trie)

    def _check_prefill_relay(self, trie):
        from sglang.kernels.ops.sampling import _single_beam_trie, _single_beam_vocab

        widths = (33, 34, 35, 36) * 3
        # Distinct peaks, with an exp sum rounding to one for either
        # normalizer. Include a final step and a request that declines.
        logits = torch.full((len(widths), VOCAB), -1e6, device="cuda")
        start = TOKEN_START if trie is not None else 0
        ids = torch.arange(CODEBOOK, device="cuda")
        logits[:, start : start + CODEBOOK] = -32 * (
            (ids[None, :] - torch.arange(len(widths), device="cuda")[:, None])
            % CODEBOOK
        )
        module, fn = (
            (_single_beam_trie, "try_select_single_trie")
            if trie is not None
            else (_single_beam_vocab, "try_select_single_vocab")
        )

        def run(mega):
            coord, reqs = _setup(trie, widths, mega_enabled=mega)
            reqs[2].is_retracted = True
            if trie is None:
                reqs[0].beam_group.max_new_tokens = 1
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
                    selected.append(
                        (
                            msgspec.structs.asdict(g.last_staged_selection()),
                            g.trie_prefix_codes,
                            req.output_ids,
                        )
                    )
            return selected, coord.future_map.tokens

        accepted = []
        launch = getattr(module, fn)

        def decline_one(**kwargs):
            leaders = kwargs["leader_rows"]
            if 6 in leaders:
                return None
            result = launch(**kwargs)
            if result is not None:
                accepted.extend(leaders)
            return result

        original = BeamCoordinator.group_topk_logprobs
        fallback = []

        def track_original(coord, group, *args, **kwargs):
            fallback.append(group.leader.kv.req_pool_idx)
            return original(coord, group, *args, **kwargs)

        expected = run(mega=False)
        with (
            patch.object(module, fn, side_effect=decline_one),
            patch.object(BeamCoordinator, "group_topk_logprobs", track_original),
        ):
            actual = run(mega=True)
        self.assertEqual(fallback, [6])
        self.assertCountEqual(accepted, [0, 1, 3, 4, 7, 8, 9, 10, 11])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_batched_decode_follows_mega(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative decode requires SM90, SM100 or SM120")
        hidden = torch.empty((8 * 2048 + 1, 64), dtype=torch.bfloat16, device="cuda")
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE)

        def deferred(*, codebook=8192, rows=256):
            return defer_mega_merge(
                hidden[:rows], metadata, vocab_size=151936, trie_codebook_size=codebook
            )

        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(256),
            patch(
                "sglang.kernels.ops.sampling._single_beam.is_reduction_ready",
                return_value=True,
            ),
        ):
            self.assertTrue(deferred())
            self.assertFalse(deferred(codebook=16384))
            self.assertTrue(deferred(rows=512))
            self.assertTrue(deferred(rows=8 * 256))
            self.assertFalse(deferred(rows=257))
            self.assertTrue(deferred(rows=9 * 256))
            with envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None):
                self.assertTrue(deferred(rows=257))
                self.assertTrue(deferred(rows=8 * 256 + 1))
                self.assertTrue(deferred(rows=8 * 2048))
                self.assertTrue(deferred(rows=8 * 2048 + 1))
            with envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(False):
                self.assertFalse(deferred())
            with envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(False):
                self.assertFalse(
                    asks_logits_in_lm_head_dtype(
                        _DenseModelConfig, runs_shared_context_attention=False
                    )
                )
                self.assertTrue(deferred())

    def test_prefill_is_independent_of_decode_calibration(self):
        from cutlass.base_dsl.common import DSLBaseError

        from sglang.kernels.ops.sampling import _single_beam, _single_beam_trie

        trie = _make_trie()
        hidden = torch.empty((256, 64), dtype=torch.bfloat16, device="cuda")
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(256),
            patch.dict(_single_beam._MODES, clear=True),
            patch.object(_single_beam, "supported_arch", return_value=True),
            patch.object(
                _single_beam, "_calibrate", side_effect=DSLBaseError("JIT failed")
            ) as calibrate,
            patch.object(_single_beam_trie, "prepare_trie_prefill", return_value=True),
            patch.object(
                _single_beam_trie, "build_single_trie_metadata", return_value=object()
            ),
        ):
            selector = MegaBeamSelector(trie, vocab_size=151936)
            self.assertEqual(list(selector._single_metadata), [0])
            self.assertFalse(
                defer_mega_merge(
                    hidden,
                    LogitsMetadata(forward_mode=ForwardMode.DECODE),
                    vocab_size=151936,
                    trie_codebook_size=CODEBOOK,
                )
            )
            self.assertIsNone(_single_beam.get_reduction_mode(hidden.device, False))
            calibrate.assert_called_once_with(hidden.device, False, 1187)

    def test_trie_index_oom_preserves_other_depth_and_original_csr(self):
        trie = _make_trie(sparse_level2=True)
        with (
            patch(
                "sglang.srt.beam_search.mega_selection._prepare_trie_reduction",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.sampling._single_beam_trie.prepare_trie_prefill",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.sampling._single_beam_trie.prepare_trie_decode",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.sampling._single_beam_trie.build_single_trie_metadata",
                side_effect=[
                    object(),
                    SimpleNamespace(max_degree=1),
                    torch.cuda.OutOfMemoryError(),
                ],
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
        from sglang.kernels.ops.sampling._single_beam import num_tiles

        trie = _make_trie(sparse_level2=True)
        trie.level1_masks[:, 1] = True
        widths, depths = (33, 34, 35, 34), (1, 2, 1, 2)
        rows = sum(widths)
        vocab = 151936
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
        ):
            selector = MegaBeamSelector(trie, vocab_size=vocab)
        logits = torch.full((rows, CODEBOOK), -100.0, device="cuda")
        logits[:, 0] = 0
        logits[:, 1] = -0.5
        # Each 128-column tile carries its maximum and shifted exp sum.
        # Move the last tile's peak between rows to expose stale reductions.
        pairs = torch.ones((rows, num_tiles(vocab), 2), device="cuda")
        pairs[..., 0] = -4.5
        stats = pairs.view(torch.int64).squeeze(-1)
        cache = TrieSelectionGraphCache()

        def run(*, mega, detach=False):
            coord, batch = _decode_batch(trie, widths, depths)
            coord._mega_selector = selector if mega else None
            coord._trie_selection_graph_cache = cache if mega else None
            out = LogitsProcessorOutput(
                next_token_logits=logits,
                beam_normalizer=(
                    None if mega else merge_tile_stats(stats, pack_tile_max=False)
                ),
                beam_tile_stats=stats if mega else None,
            )
            fb = SimpleNamespace(positions=torch.zeros(rows, device="cuda"))
            capture_pre_sample_logits(batch, fb, out)
            if mega:
                self.assertIs(out.beam.tile_stats, stats)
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
                        _selection_bits(sel),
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
            pairs[:, -1, 0].copy_(maxima)
            expected = run(mega=False)
            replays = cache.replays
            missing = {omitted: None} if omitted in (1, 2) else {}
            with (
                patch.dict(selector._single_metadata, missing),
                patch.object(
                    selector, "try_select", wraps=selector.try_select
                ) as launch,
                patch.object(
                    _single_beam_trie,
                    "_trie_module",
                    wraps=_single_beam_trie._trie_module,
                ) as module,
            ):
                if omitted == "jit":
                    module.return_value = None
                actual = run(mega=True, detach=omitted == "detached")
                if omitted == "detached":
                    # No smaller segment could rejoin these K1 views.
                    launch.assert_not_called()
            count = 0 if omitted is None else 2 if missing else 4
            self.assertEqual(cache.replays - replays, count, omitted)
            comparisons.append((actual, expected))
        for actual, expected in comparisons:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_trie_graph_replay_preserves_pending_state_per_group(self):
        # Without deferred K1 statistics both configurations use the original graph.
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

    @staticmethod
    def _pipeline_inputs(trie):
        """Use one-hot hidden rows to make both GEMM and the ranking exact.

        The three steps occupy disjoint digits in the path score. Each row's
        only peak is zero, at least 32 above the next logit, so the shifted
        exp sum rounds to one. Decode rotates token IDs by physical K1 row:
        reading the wrong leader or member changes the returned sequence.
        """
        rows = sum(MIXED_WIDTHS)
        sizes = (len(MIXED_WIDTHS), rows, rows)
        hidden = torch.eye(HIDDEN, device="cuda", dtype=torch.bfloat16)
        weight = hidden.new_full((VOCAB, HIDDEN), -(2**29))
        columns = CODEBOOK if trie is not None else 256
        ids = torch.arange(columns, device="cuda")[:, None]
        offset = 0
        for step, (count, scale) in enumerate(
            zip(sizes, (4096, 32, 2**19), strict=True)
        ):
            start = trie.config.token_start_for_depth(step) if trie is not None else 0
            shift = torch.arange(count, device="cuda") if step else 0
            weight[start : start + columns, offset : offset + count] = -scale * (
                (ids - shift) % columns
            )
            offset += count
        processor = LogitsProcessor(
            SimpleNamespace(vocab_size=VOCAB), skip_all_gather=True
        )
        if trie is not None:
            processor.beam_trie_output_head = BeamTrieOutputHead(trie.config, VOCAB)
        return processor, _FakeLmHead(weight), hidden[:offset].split(sizes)

    def _run_pipeline(self, coord, reqs, inputs):
        processor, lm_head, states = inputs
        accepted = []
        selector = coord._mega_selector
        if selector is not None:
            select = selector.try_select

            def track_success(step, groups, **kwargs):
                result = select(step, groups, **kwargs)
                if result is not None:
                    accepted.extend((g.num_generated, g.beam_width) for g in groups)
                return result

            with patch.object(selector, "try_select", side_effect=track_success):
                self._relay_steps(coord, reqs, processor, lm_head, states)
            # Small-k requests use the original CUDA topk at every depth.
            self.assertEqual(
                accepted,
                [
                    (tick, width)
                    for tick in range(3)
                    for width in MIXED_WIDTHS
                    if width > 32
                ],
            )
        else:
            self._relay_steps(coord, reqs, processor, lm_head, states)

    def _relay_steps(self, coord, reqs, processor, lm_head, states):
        trie = coord.trie_constraint is not None
        for tick, hidden in enumerate(states):
            mode = ForwardMode.DECODE if tick else ForwardMode.EXTEND
            rows = len(hidden)
            ids = torch.zeros(rows, dtype=torch.int64, device="cuda")
            metadata = LogitsMetadata(
                forward_mode=mode,
                extend_seq_lens=None if tick else torch.ones_like(ids),
                logits_in_lm_head_dtype=bool(tick) and not trie,
                beam_trie_levels=torch.full_like(ids, tick) if tick and trie else None,
                # The graph runner may provide a dense buffer. K1 must not use it.
                next_token_logits_buffer=(
                    torch.empty((rows, VOCAB), device="cuda", dtype=torch.float32)
                    if tick == 1 and trie
                    else None
                ),
            )
            out = processor(ids, hidden, lm_head, metadata)
            if tick and trie and coord._mega_selector is not None:
                self.assertIsNotNone(out.beam_tile_stats)
                self.assertIsNone(out.beam_normalizer)
                self.assertEqual(out.beam_tile_stats.dtype, torch.int64)
                self.assertEqual(
                    out.beam_tile_stats.shape, (rows, (VOCAB + 127) // 128)
                )
                self.assertTrue(out.beam_tile_stats.is_contiguous())
                if tick == 1:
                    self.assertNotEqual(
                        out.beam_tile_stats.data_ptr(),
                        metadata.next_token_logits_buffer.data_ptr(),
                    )
            else:
                self.assertIsNone(out.beam_tile_stats)
            batch = SimpleNamespace(
                reqs=reqs,
                beam_tail=None,
                forward_mode=mode,
                forward_iter=tick,
                spec_algorithm=SimpleNamespace(is_none=lambda: True),
            )
            if tick:
                entries, start = [], 0
                for i, req in enumerate(reqs):
                    req.kv.kv_committed_len = PROMPT_LEN + tick
                    group = req.beam_group
                    end = start + group.beam_width - 1
                    entries.append(BeamTailEntry(group, i, start, end))
                    start = end
                batch.beam_tail = BeamTail(len(reqs), entries)
            forward = SimpleNamespace(forward_mode=mode, positions=ids)
            capture_pre_sample_logits(batch, forward, out)
            coord.maybe_select_and_relay(batch, SimpleNamespace(logits_output=out))
            if tick and trie:
                self.assertIsNone(out.beam.tile_stats)
            # Save the relay before the following step overwrites it.
            for req in reqs:
                group = req.beam_group
                self.assertEqual(group.num_generated, tick + 1)
                req.relays.append(coord.future_map.tokens[group.all_rows])

    def _pipeline_result(self, coord, reqs):
        states = []
        for req in reqs:
            group = req.beam_group
            steps = []
            for tick, selection in group._pending_steps:
                steps.append((tick, _selection_bits(selection)))
            self.assertEqual(len(steps), 3)
            self.assertEqual(len(group.pending_orphans), 1)
            self.assertTrue(group.commit_pending())
            states.append(
                (
                    steps,
                    group.trie_prefix_codes,
                    group.pending_orphans,
                    req.relays,
                    [msgspec.structs.asdict(beam) for beam in group.finalize()],
                )
            )
        return states, coord.req_to_token_pool.req_to_token

    def _check_pipeline(self, trie):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")
        with (
            published_topology(),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
        ):
            inputs = self._pipeline_inputs(trie)
            results = []
            for mega in (False, True):
                with envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega):
                    coord, reqs = _setup(trie, MIXED_WIDTHS, mega_enabled=mega)
                    self.assertEqual(coord._mega_selector is not None, mega)
                    self._run_pipeline(coord, reqs, inputs)
                    results.append(self._pipeline_result(coord, reqs))
            torch.testing.assert_close(*results, atol=0, rtol=0)

    def test_two_stage_pipeline_matches_default_on_dense_and_sparse_tries(self):
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                self._check_pipeline(_make_trie(sparse_level2=sparse))

    def test_non_trie_native_decode_matches_default(self):
        self._check_pipeline(None)

    def test_launch_half_never_syncs_host_with_mega_enabled(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")
        trie = _make_trie(sparse_level2=True)
        with (
            published_topology(),
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
        ):
            inputs = self._pipeline_inputs(trie)
            # Calibration, index construction and first JIT run belong outside
            # the scheduler's launch half. Check only warm execution.
            self._run_pipeline(*_setup(trie, MIXED_WIDTHS, mega_enabled=True), inputs)
            coord, reqs = _setup(trie, MIXED_WIDTHS, mega_enabled=True)
            self.assertIsNotNone(coord._mega_selector)
            torch.cuda.synchronize()
            previous_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                self._run_pipeline(coord, reqs, inputs)
            finally:
                torch.cuda.set_sync_debug_mode(previous_mode)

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
                # Non-trie selection always consumes the model's logits.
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
