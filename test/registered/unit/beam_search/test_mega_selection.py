# SPDX-License-Identifier: Apache-2.0
"""Exercise Mega beam selection from LM-head projection through coordinator relay."""

import unittest
from contextlib import contextmanager
from itertools import islice, product
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.kernels.ops.gemm.beam.tiles import num_tiles
from sglang.srt.beam_search import coordinator
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.joint_select import FinalSelect
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.mega_selection import (
    MegaBeamSelector,
    decode_projection,
    defer_mega_merge,
    mega_selection_enabled,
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
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.beam_runtime import beam_batch, beam_coordinator, beam_leader
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

TOKEN_START = 1000
CODEBOOK = 64
VOCAB = 16384
HIDDEN = 1024
PROMPT_LEN = 5
MIXED_WIDTHS = (8, 100, 16, 64)


class _Rows:
    """One pool of physical row IDs for both KV mappings and relayed tokens."""

    device = torch.device("cuda")

    def __init__(self, widths):
        n = sum(widths)
        self.free = iter(range(len(widths), n))
        self.req_to_token = torch.arange(
            n * 16, dtype=torch.int32, device=self.device
        ).view(n, 16)
        self.tokens = torch.zeros(n, dtype=torch.int64, device=self.device)

    def take_rows(self, n):
        rows = list(islice(self.free, n))
        if len(rows) != n:
            raise AssertionError("fixture ran out of member rows")
        return rows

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
        config=TrieOutputHeadConfig("", TOKEN_START, CODEBOOK, 3),
        root_mask=root.cuda(),
        level1_masks=level1.cuda(),
        level2_masks=None if sparse_level2 else level2.cuda(),
        level2_sparse=level2_sparse,
        level_cardinalities=(int(root.sum()), int(level1.sum()), int(level2.sum())),
    )


def _setup(trie, widths, *, mega=True):
    pool = _Rows(widths)
    with envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega):
        coord = beam_coordinator(pool, vocab=VOCAB, trie=trie, future_map=pool)
    coord._num_live_groups = len(widths)
    reqs = [
        beam_leader(i, w, PROMPT_LEN, device="cuda", trie=True)
        for i, w in enumerate(widths)
    ]
    for req in reqs:
        req.beam_group.trie_prefix_codes = torch.empty(
            (1, 0), dtype=torch.long, device="cuda"
        )
    return coord, reqs


def _decode_batch(trie, widths, depths, *, mega=True):
    coord, reqs = _setup(trie, widths, mega=mega)
    for i, (req, depth, width) in enumerate(zip(reqs, depths, widths, strict=True)):
        group = req.beam_group
        group.num_generated = depth
        group.prompt_len += i
        group.frontier_cum_logprobs = torch.zeros(width, device="cuda")
        group.trie_prefix_codes = (
            torch.arange(width * depth, device="cuda").view(width, depth) % CODEBOOK
        )
        req.kv.kv_committed_len = req.kv.kv_allocated_len = group.prompt_len + depth
        coord._spawn_member_rows(group, req)
    return coord, beam_batch(reqs, 3)


def _relay(coord, reqs, tick, out, *, base=0, chunked_req=None):
    batch = beam_batch(reqs, base + tick, prefill=tick == 0)
    for req in reqs:
        req.kv.kv_committed_len = req.beam_group.prompt_len + tick
    batch.positions = torch.arange(len(out.next_token_logits), device="cuda")
    capture_pre_sample_logits(batch, batch, out)
    coord.maybe_select_and_relay(
        batch, SimpleNamespace(logits_output=out), chunked_req=chunked_req
    )


@contextmanager
def _track(selector, *, decline=None):
    """Observe actual launches and optionally force a segment to split."""
    calls, accepted = [], []
    launch = selector.try_select

    def attempt(step, groups, **kwargs):
        rows = kwargs["leader_rows"]
        calls.append(kwargs)
        if decline in rows:
            return None
        result = launch(step, groups, **kwargs)
        if result is not None:
            accepted.extend(
                (g.num_generated, row) for g, row in zip(groups, rows, strict=True)
            )
        return result

    with patch.object(selector, "try_select", side_effect=attempt):
        yield calls, accepted


def _snapshot(coord, reqs):
    # Preserve uncommitted steps until after all graph replays to catch aliasing.
    states = []
    for req in reqs:
        group = req.beam_group
        steps = [
            (tick, msgspec.structs.asdict(sel)) for tick, sel in group._pending_steps
        ]
        states.append(
            (steps, group.trie_prefix_codes, group.pending_orphans, req.output_ids)
        )
    return states, coord.req_to_token_pool.req_to_token, coord.future_map.tokens


def _processor(trie, *, cls=LogitsProcessor):
    processor = cls(SimpleNamespace(vocab_size=VOCAB), skip_all_gather=True)
    processor.beam_trie_output_head = BeamTrieOutputHead(trie.config, VOCAB)
    return processor


class _FakeLmHead(VocabParallelEmbedding):
    def __init__(self, weight: torch.Tensor):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.quant_method = None


class TestMegaDispatch(CustomTestCase):
    def test_hip_uses_default_selection(self):
        # ROCm exposes "cuda" device names as well, but cannot launch PTX.
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True),
            patch.object(torch.version, "hip", "6.3"),
        ):
            self.assertFalse(mega_selection_enabled())

    def test_no_trie_keeps_original_selection(self):
        for fast in (False, True):
            with (
                self.subTest(fast=fast),
                envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(fast),
                patch.object(coordinator, "mega_selection_enabled", return_value=True),
            ):
                coord = beam_coordinator(SimpleNamespace(device="cuda"), vocab=VOCAB)
                self.assertIsNone(coord._mega_selector)
                self.assertEqual(coord._use_fast_vocab_selection, fast)
                group = SimpleNamespace(num_candidates=64)
                with patch.object(coordinator, "_rows_topk_logprobs") as ordinary:
                    coord.group_topk_logprobs(group, [])
                ordinary.assert_called_once_with([], 64, use_row_logsumexp_kernel=fast)


class TestMegaSelection(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA is required")
        self.enterContext(envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(True))
        self.enterContext(
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True)
        )
        self.enterContext(envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None))

    def _require_cooperative(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)):
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")

    def test_selector_shape_boundaries(self):
        with envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(False):
            trie = MegaBeamSelector(_make_trie(sparse_level2=True))
        group = SimpleNamespace(num_generated=1, beam_width=256)
        self.assertFalse(trie.can_select(group))
        trie._metadata_by_depth[1] = object()
        for depth, width, trie_ok in (
            (1, 32, False),
            (1, 256, True),
            (1, 257, True),
            (1, 2048, True),
            (1, 2049, False),
            (0, 32, False),
            (0, 2048, False),
        ):
            group.num_generated, group.beam_width = depth, width
            self.assertEqual(trie.can_select(group), trie_ok, (depth, width))
        trie._metadata_by_depth[0] = object()
        self.assertTrue(trie.can_select(group))

    def test_trie_projection_preserves_parent_order(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The compact BF16 projection fix targets SM120")

        from sglang.kernels.ops.gemm.beam.trie_head_projection import merge_tile_stats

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
        self.enterContext(published_topology())
        self.enterContext(envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(256))
        processor = _processor(_make_trie())
        with (
            envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(False),
            patch("sglang.srt.beam_search.trie_output_head.Sm120Bf16Linear") as linear,
        ):
            compute_beam_trie_logits(processor, hidden, lm_head, metadata)
            linear.supports.assert_not_called()

        # Compare Mega's chunked fallback and fused projection on the same rows.
        with patch(
            "sglang.srt.beam_search.trie_output_head.defer_mega_merge",
            return_value=False,
        ):
            chunked = compute_beam_trie_logits(processor, hidden, lm_head, metadata)
        fused = compute_beam_trie_logits(processor, hidden, lm_head, metadata)
        self.assertIsNone(chunked.tile_stats)
        self.assertIsNone(fused.normalizer)
        fused_norm = merge_tile_stats(fused.tile_stats)
        torch.testing.assert_close(chunked.normalizer, fused_norm, atol=5e-6, rtol=0)
        for out, norm in ((chunked, chunked.normalizer), (fused, fused_norm)):
            scores = out.logits[:2, 0] - norm[:2].sum(dim=1)
            self.assertEqual(scores.argmax().item(), 1)
            torch.testing.assert_close(scores, expected, atol=5e-6, rtol=0)

    def test_custom_logits_processor_keeps_model_transforms(self):
        class MaskedProcessor(LogitsProcessor):
            def _get_logits(self, *args, **kwargs):
                logits = super()._get_logits(*args, **kwargs)
                logits[:, -1] = -torch.inf
                return logits

        self.enterContext(published_topology())
        hidden = torch.zeros((2, 64), dtype=torch.bfloat16, device="cuda")
        lm_head = _FakeLmHead(hidden.new_zeros((VOCAB, 64)))
        ids = torch.zeros(2, dtype=torch.long, device="cuda")
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, beam_trie_levels=ids)
        out = _processor(_make_trie(), cls=MaskedProcessor)(
            ids, hidden, lm_head, metadata
        )
        self.assertIsNone(out.beam_normalizer)
        self.assertEqual(out.next_token_logits.shape, (2, VOCAB))
        self.assertTrue(torch.isneginf(out.next_token_logits[:, -1]).all())

    def test_prefill_skips_unready_leaders_and_preserves_relay(self):
        self._require_cooperative()
        trie = _make_trie()
        widths = (33, 34, 35, 36) * 3
        # Distinct peaks, with an exp sum rounding to one for either
        # normalizer. Include a request that declines.
        logits = torch.full((len(widths), VOCAB), -1e6, device="cuda")
        start = TOKEN_START
        ids = torch.arange(CODEBOOK, device="cuda")
        logits[:, start : start + CODEBOOK] = -32 * (
            (ids[None, :] - torch.arange(len(widths), device="cuda")[:, None])
            % CODEBOOK
        )

        def run(mega):
            coord, reqs = _setup(trie, widths, mega=mega)
            reqs[2].is_retracted = True
            out = LogitsProcessorOutput(next_token_logits=logits)
            if mega:
                original = BeamCoordinator.group_topk_logprobs
                with (
                    _track(coord._mega_selector, decline=6) as (calls, accepted),
                    patch.object(
                        BeamCoordinator,
                        "group_topk_logprobs",
                        autospec=True,
                        side_effect=original,
                    ) as fallback,
                ):
                    _relay(coord, reqs, 0, out, chunked_req=reqs[5])
                fallback.assert_called_once()
                self.assertIs(fallback.call_args.args[1], reqs[6].beam_group)
                sizes = [len(c["leader_rows"]) for c in calls]
                self.assertEqual(max(sizes), 10)
                self.assertCountEqual(
                    [i for _, i in accepted], [0, 1, 3, 4, 7, 8, 9, 10, 11]
                )
            else:
                _relay(coord, reqs, 0, out, chunked_req=reqs[5])
            for i, req in enumerate(reqs):
                self.assertEqual(req.beam_group.num_generated, int(i not in (2, 5)))
            return _snapshot(coord, reqs)

        torch.testing.assert_close(run(False), run(True), rtol=0, atol=0)

    def test_batched_decode_follows_mega(self):
        self._require_cooperative()
        hidden = torch.empty((8 * 2048 + 1, 64), dtype=torch.bfloat16, device="cuda")
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE)

        def deferred(*, codebook=8192, rows=256):
            return defer_mega_merge(
                hidden[:rows], metadata, vocab_size=151936, trie_codebook_size=codebook
            )

        with envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(256):
            self.assertFalse(deferred(codebook=16384))
            for rows in (256, 512, 8 * 256, 9 * 256):
                self.assertTrue(deferred(rows=rows))
            self.assertFalse(deferred(rows=257))
        for rows in (257, 8 * 256 + 1, 8 * 2048, 8 * 2048 + 1):
            self.assertTrue(deferred(rows=rows))
        with envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(False):
            self.assertFalse(deferred())
        with envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(False):
            self.assertTrue(deferred())

    def test_preparation_failure_only_disables_affected_depths(self):
        from sglang.kernels.ops.sampling.beam import common, trie_metadata
        from sglang.kernels.ops.sampling.beam.mega import trie as mega_trie

        meta = object()
        with (
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(256),
            patch.object(common, "supported_arch", return_value=True),
            patch(
                "sglang.kernels.ops.sampling.beam.mega.jit.prepare_tile_merge"
            ) as merge,
            patch.object(mega_trie, "prepare_trie_prefill", return_value=True),
            patch.object(
                mega_trie, "prepare_trie_decode", return_value=False
            ) as decode,
            patch.object(
                trie_metadata, "build_trie_metadata", return_value=meta
            ) as build,
        ):
            trie = _make_trie()
            selector = MegaBeamSelector(trie, vocab_size=151936)
            merge.assert_called_once_with(trie.root_mask.device)
            self.assertEqual(decode.call_count, 2)
            self.assertEqual(list(selector._metadata_by_depth), [0])

            trie = _make_trie(sparse_level2=True)
            original = trie.level2_sparse
            decode.return_value = True
            build.side_effect = [object(), meta, torch.cuda.OutOfMemoryError()]
            selector = MegaBeamSelector(trie, vocab_size=151936)

        self.assertEqual(list(selector._metadata_by_depth), [0, 1])
        self.assertIs(trie.level2_sparse, original)
        csr = build.call_args.kwargs["sparse_csr"]
        self.assertIs(csr[0], original.keys)
        self.assertIs(csr[1], original.offsets)
        self.assertIs(csr[2], original.values)
        self.assertEqual(csr[3], original.max_children)

    def test_oversized_d1_segment_preserves_physical_rows_and_kv(self):
        self._require_cooperative()
        from sglang.kernels.ops.sampling.beam.mega import trie as mega_trie

        widths = (33, 257, 67, 65, 128, 513, 37)
        coord, batch = _decode_batch(_make_trie(), widths, (1,) * len(widths))
        rows = sum(widths)
        # Code 0 is valid for every parent. Give it the physical row's score
        # with zero LSE so each group reverses its KV rows. A second remap
        # would undo the first.
        logits = torch.full((rows, CODEBOOK), -torch.inf, device="cuda")
        logits[:, 0] = torch.arange(-rows, 0, device="cuda")
        pairs = torch.ones((rows, num_tiles(VOCAB), 2), device="cuda")
        pairs[..., 0] = -1e6
        pairs[:, 0, 0] = 0
        out = LogitsProcessorOutput(
            next_token_logits=logits,
            beam_tile_stats=pairs.view(torch.int64).squeeze(-1),
        )
        fb = SimpleNamespace(positions=torch.zeros(rows, device="cuda"))
        capture_pre_sample_logits(batch, fb, out)
        table = coord.req_to_token_pool.req_to_token
        expected = table.clone()

        # Limit only the prepared D1 device table. The selector rejects
        # oversized segments before launching the real K2 kernel.
        modules = mega_trie._trie_module.modules
        key = (logits.device, 1, False, True)
        with (
            patch.dict(modules, {key: modules[key]._replace(capacity=3)}),
            _track(coord._mega_selector) as (calls, accepted),
        ):
            coord.select_and_relay_decode(batch, out)

        self.assertEqual(
            [c["leader_rows"] for c in calls],
            [tuple(range(7)), (0, 1, 2), (3, 4, 5, 6), (3, 4), (5, 6)],
        )
        self.assertEqual(accepted, [(1, i) for i in range(len(widths))])
        for req in batch.reqs:
            group = req.beam_group
            self.assertEqual(group.num_generated, 2)
            (orphans,) = group.pending_orphans
            # The fixture allocates KV rows in the projection's physical order.
            ids = group.all_rows
            old = expected[ids, group.prompt_len]
            new = old.flip(0)
            expected[ids, group.prompt_len] = new
            self.assertTrue(torch.equal(orphans.old_mapping[:, 0], old))
            self.assertTrue(torch.equal(orphans.new_mapping[:, 0], new))
            scores = logits[ids.flip(0), 0]
            self.assertTrue(torch.equal(group.frontier_cum_logprobs, scores))
        self.assertTrue(torch.equal(table, expected))

    def test_batched_trie_mixed_depth_and_partial_fallback(self):
        self._require_cooperative()
        from sglang.kernels.ops.gemm.beam.trie_head_projection import merge_tile_stats
        from sglang.kernels.ops.sampling.beam.mega import trie as mega_trie

        trie = _make_trie(sparse_level2=True)
        trie.level1_masks[:, 1] = True
        widths, depths = (33, 34, 35, 34), (1, 2, 1, 2)
        rows = sum(widths)
        vocab = 151936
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
            coord, batch = _decode_batch(trie, widths, depths, mega=False)
            coord._mega_selector = selector if mega else None
            coord._trie_selection_graph_cache = cache if mega else None
            out = LogitsProcessorOutput(
                next_token_logits=logits,
                beam_normalizer=None if mega else merge_tile_stats(stats),
                beam_tile_stats=stats if mega else None,
            )
            fb = SimpleNamespace(positions=torch.zeros(rows, device="cuda"))
            capture_pre_sample_logits(batch, fb, out)
            if mega:
                self.assertIs(out.beam.tile_stats, stats)
                projection = decode_projection(selector, out.beam)
                self.assertIs(projection.tile_stats, stats)
                self.assertEqual(len(projection.logits), rows)
            if detach:
                out.beam.tail_logits = out.beam.tail_logits.clone()
            coord.select_and_relay_decode(batch, out)
            for req, depth in zip(batch.reqs, depths, strict=True):
                group = req.beam_group
                self.assertEqual(group.num_generated, depth + 1)
                self.assertEqual(len(group.pending_orphans), int(depth == 1))
                ((tick, sel),) = group._pending_steps
                self.assertEqual(tick, 3)
                self.assertEqual(isinstance(sel, FinalSelect), depth == 2)
            return _snapshot(coord, batch.reqs)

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
                patch.dict(selector._metadata_by_depth, missing),
                _track(selector) as (calls, _),
                patch.object(
                    mega_trie, "_trie_module", wraps=mega_trie._trie_module
                ) as module,
            ):
                if omitted == "jit":
                    module.return_value = None
                actual = run(mega=True, detach=omitted == "detached")
                if omitted == "detached":
                    self.assertFalse(calls)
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
            coord, reqs = _setup(trie, widths * 2, mega=mega)
            coord._trie_selection_graph_cache = cache
            for k, active in enumerate((reqs[:n], reqs[n:][::-1])):
                for i, req in enumerate(active):
                    group = req.beam_group
                    if group.beam_width == 12:
                        group.stop_token_ids = torch.tensor([0], device="cuda")
                    group.prompt_len = req.kv.kv_allocated_len = PROMPT_LEN + i
                for depth in (0, 1, 2):
                    rows = sum(widths) if depth else n
                    full = torch.randn((rows, VOCAB), generator=gen, device="cuda")
                    out = LogitsProcessorOutput(next_token_logits=full)
                    if depth:
                        start = trie.config.token_start_for_depth(depth)
                        out.next_token_logits = full[
                            :, start : start + CODEBOOK
                        ].contiguous()
                        maxima = full.amax(dim=1)
                        out.beam_normalizer = torch.stack(
                            (maxima, full.logsumexp(dim=1) - maxima), dim=1
                        )
                    _relay(coord, active, depth, out, base=3 * k)

            for req in reqs:
                group = req.beam_group
                self.assertEqual(len(group.pending_orphans), 1)
                self.assertIsInstance(group.last_staged_selection(), FinalSelect)
            return _snapshot(coord, reqs)

        for mega in (False, True):
            with self.subTest(mega=mega):
                cache = TrieSelectionGraphCache()
                eager = run(mega, None)
                with patch.object(
                    coordinator, "remap_kv_mapping", wraps=coordinator.remap_kv_mapping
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
        columns = CODEBOOK
        ids = torch.arange(columns, device="cuda")[:, None]
        offset = 0
        for step, (count, scale) in enumerate(
            zip(sizes, (4096, 32, 2**19), strict=True)
        ):
            start = trie.config.token_start_for_depth(step)
            shift = torch.arange(count, device="cuda") if step else 0
            weight[start : start + columns, offset : offset + count] = -scale * (
                (ids - shift) % columns
            )
            offset += count
        return _processor(trie), _FakeLmHead(weight), hidden[:offset].split(sizes)

    def _run_pipeline(self, coord, reqs, inputs):
        selector = coord._mega_selector
        if selector is None:
            return self._relay_steps(coord, reqs, *inputs)
        with _track(selector) as (_, accepted):
            self._relay_steps(coord, reqs, *inputs)
        # Only leaders 1 and 3 exceed the width-32 native topk threshold.
        self.assertEqual(accepted, list(product(range(3), (1, 3))))

    def _relay_steps(self, coord, reqs, processor, lm_head, states):
        for req in reqs:
            req.relays = []
        for tick, hidden in enumerate(states):
            mode = ForwardMode.DECODE if tick else ForwardMode.EXTEND
            rows = len(hidden)
            ids = torch.zeros(rows, dtype=torch.int64, device="cuda")
            # A dense graph buffer must not alias compact statistics.
            buffer = None
            if tick == 1:
                buffer = torch.empty((rows, VOCAB), device="cuda", dtype=torch.float32)
            metadata = LogitsMetadata(
                forward_mode=mode,
                extend_seq_lens=None if tick else torch.ones_like(ids),
                beam_trie_levels=torch.full_like(ids, tick) if tick else None,
                next_token_logits_buffer=buffer,
            )
            out = processor(ids, hidden, lm_head, metadata)
            stats = out.beam_tile_stats
            if tick and coord._mega_selector is not None:
                self.assertIsNone(out.beam_normalizer)
                self.assertEqual(stats.dtype, torch.int64)
                self.assertEqual(stats.shape, (rows, num_tiles(VOCAB)))
                self.assertTrue(stats.is_contiguous())
                if buffer is not None:
                    self.assertNotEqual(stats.data_ptr(), buffer.data_ptr())
            else:
                self.assertIsNone(stats)
            _relay(coord, reqs, tick, out)
            if tick:
                self.assertIsNone(out.beam.tile_stats)
            for req in reqs:
                self.assertEqual(req.beam_group.num_generated, tick + 1)
                req.relays.append(coord.future_map.tokens[req.beam_group.all_rows])

    def _pipeline_result(self, coord, reqs):
        states = _snapshot(coord, reqs)
        results = []
        for req in reqs:
            group = req.beam_group
            self.assertEqual(len(group._pending_steps), 3)
            self.assertEqual(len(group.pending_orphans), 1)
            self.assertTrue(group.commit_pending())
            results.append(
                (req.relays, [msgspec.structs.asdict(b) for b in group.finalize()])
            )
        return states, results

    def test_full_pipeline_and_sync_free_relay(self):
        self._require_cooperative()
        self.enterContext(published_topology())
        paths = {"dense": _make_trie(), "csr": _make_trie(True)}
        for name, trie in paths.items():
            with self.subTest(path=name):
                inputs = self._pipeline_inputs(trie)
                results = []
                for mega in (False, True):
                    with envs.SGLANG_ENABLE_BEAM_MEGA_SELECTION.override(mega):
                        coord, reqs = _setup(trie, MIXED_WIDTHS, mega=mega)
                        self.assertEqual(coord._mega_selector is not None, mega)
                        self._run_pipeline(coord, reqs, inputs)
                        results.append(self._pipeline_result(coord, reqs))
                torch.testing.assert_close(*results, atol=0, rtol=0)
                if name == "csr":
                    self._check_sync_free_relay(trie, inputs)

    def _check_sync_free_relay(self, trie, inputs):
        # Only measure the warmed launch half, outside setup and JIT.
        coord, reqs = _setup(trie, MIXED_WIDTHS)
        torch.cuda.synchronize()
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            self._run_pipeline(coord, reqs, inputs)
        finally:
            torch.cuda.set_sync_debug_mode(previous)


if __name__ == "__main__":
    unittest.main(verbosity=3)
