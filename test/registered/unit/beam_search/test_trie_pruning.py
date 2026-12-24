# SPDX-License-Identifier: Apache-2.0
"""Exercise the D1 projection and the selector's fallback on CPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.sampling.beam import d1_pruning
from sglang.kernels.ops.sampling.beam.d1_pruning import plans as planning
from sglang.kernels.ops.sampling.beam.d1_pruning.plans import D1ProjectionPlans
from sglang.kernels.ops.sampling.beam.d1_pruning.policy import (
    admit_batch,
    capture_layouts,
)
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.trie_output_head import DeferredTrieProjection
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.test.beam_runtime import beam_batch, beam_coordinator, beam_leader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_K1 = "sglang.kernels.ops.gemm.beam.trie_head_projection"
_HEAD = "sglang.srt.beam_search.trie_output_head"


def _batch(widths, depth=1):
    depths = (depth,) * len(widths) if isinstance(depth, int) else depth
    reqs = []
    for i, (width, depth) in enumerate(zip(widths, depths, strict=True)):
        req = beam_leader(i, width, 7, depth=depth)
        reqs.append(req)
        group = req.beam_group
        group.trie_prefix_codes = torch.empty(
            width, depth, dtype=torch.int64, device="meta"
        )
        group.frontier_cum_logprobs = torch.empty(width, device="meta")
    leaders = torch.tensor(depths) + 7
    tails = torch.repeat_interleave(leaders, torch.tensor(widths) - 1)
    batch = beam_batch(reqs, 1)
    batch.seq_lens = torch.cat((leaders, tails))
    return batch


def _output(rows, depth=1, *, meta=False, plans=None):
    # Use real model geometry without allocating a vocabulary-sized tensor.
    vocab, hidden, device = (176384, 2048, "meta") if meta else (8, 2, "cpu")
    config = SimpleNamespace(token_start=151669, codebook_size=8192, num_codebooks=3)
    head = SimpleNamespace(config=config, vocab_size=vocab)
    projection = DeferredTrieProjection(
        hidden=torch.zeros(rows, hidden, device=device, dtype=torch.bfloat16),
        weight=torch.zeros(vocab, hidden, device=device, dtype=torch.bfloat16),
        depths=torch.full((rows,), depth, device=device),
        token_start=config.token_start,
        processor=SimpleNamespace(beam_trie_output_head=head, logit_scale=None),
        plans=plans,
    )
    return LogitsProcessorOutput(next_token_logits=None, beam_projection=projection)


def _projection_module(**functions):
    return patch.dict("sys.modules", {_K1: SimpleNamespace(**functions)})


def _row_stats(rows):
    logits = torch.arange(rows * 2, dtype=torch.float32).view(rows, 2)
    return logits, torch.arange(rows).view(rows, 1)


class TestD1Pruning(CustomTestCase):
    def test_single_widths_share_a_budget_and_never_capture_on_miss(self):
        plans = D1ProjectionPlans()
        projections = {}
        for w in (512, 768, 1024, 2000):
            p = _output(w, meta=True, plans=plans).beam_projection
            plans.record(p)
            projections[w] = p
        # This budget admits W=768 on SM120 but not with the SM90 grain.
        budget = d1_pruning.graph.workspace_bytes(
            (768,), (1,), 2048, 176384, 151669, 8192, 12
        )
        metadata = SimpleNamespace(codebook_size=8192)
        with (
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_stream") as stream,
            patch.object(planning, "D1Workspace") as workspace,
            patch.object(planning, "D1ProjectionGraph") as build,
        ):
            workspace.return_value = SimpleNamespace(
                nbytes=budget, stream=stream.return_value
            )
            wide, narrow = Mock(), Mock()
            build.side_effect = [wide, narrow]
            plans.prepare(metadata, 7, fixed=None, budget_bytes=budget)
            self.assertEqual(list(plans.graphs), [((768,), (1,)), ((512,), (1,))])
            workspace.assert_called_once_with(plans.weight, budget)
            for w, graph in ((512, narrow), (768, wide), (512, narrow)):
                self.assertIs(
                    projections[w]._try_prune(_batch((w,)), 7),
                    graph.replay.return_value,
                )
            self.assertIsNone(projections[1024]._try_prune(_batch((1024,)), 7))
            self.assertIsNone(projections[512]._try_prune(_batch((512,), 2), 7))
            self.assertEqual(build.call_count, 2)
            narrow.replay.side_effect = RuntimeError("live launch")
            with self.assertRaisesRegex(RuntimeError, "live launch"):
                projections[512]._try_prune(_batch((512,)), 7)

    def test_dense_sid_workspace(self):
        def views(start, major=10, widths=(2000,)):
            return d1_pruning.graph._views(
                widths, (1,) * len(widths), 2048, 151936, start, 8192, major
            )

        for layout in (
            views(127360),
            views(1000, 9),
            views(1000, 12),
            views(1000, 10, (512, 512)),
        ):
            self.assertNotIn("band", layout[0])
        buffers, size = views(1000)
        offset, length, dtype, shape = buffers["band"]
        self.assertEqual((dtype, shape), (torch.bfloat16, (2000, 8320)))
        self.assertEqual(offset, buffers["stats"][0])
        self.assertLessEqual(offset + length, size)
        for name in ("hidden", "sid", "first"):
            start, nbytes, *_ = buffers[name]
            self.assertLessEqual(start + nbytes, offset)

    def test_projection_weight_range(self):
        check_weights = d1_pruning.graph._check_weights
        weight = torch.full((1, 2048), 1.02, dtype=torch.bfloat16)
        check_weights(weight)
        for value in (512, -512):
            check_weights(weight.fill_(value))
        for value in (516, -516, torch.nan, torch.inf, -torch.inf):
            with self.assertRaises(ValueError):
                check_weights(weight.fill_(value))

    def test_retained_rows(self):
        # Search all nonempty, aligned splits independently of the rounding
        # implementation. Prefer an even number of row groups at a midpoint.
        for major, grain in ((9, 256), (10, 256), (12, 128)):
            for width in range(257, 2049):
                expected = min(
                    range(grain, width, grain),
                    key=lambda k: (abs(2 * k - width), (k // grain) % 2),
                )
                self.assertEqual(
                    d1_pruning.retained_rows(width, major), expected, (width, major)
                )

    def test_supported_geometry(self):
        for shape in (
            (512, 2048, 176384, 151669, 8192),
            (2000, 2048, 151936, 120003, 8192),
            (2048, 4096, 196608, 151680, 4096),
            (513, 1024, 151936, 151040, 256),
            (517, 1536, 152001, 148005, 1000),
            (257, 1024, 384, 0, 128),
            (517, 1024, 151936, 0, 64),
            (517, 1024, 4093, 3994, 33),
        ):
            self.assertTrue(d1_pruning.supports_d1_projection(*shape), shape)
        for shape in (
            (256, 2048, 176384, 151669, 8192),
            (2049, 2048, 176384, 151669, 8192),
            (512, 2049, 176384, 151669, 8192),
            (512, 2048, 151936, 151669, 8192),
            (512, 2048, 196609, 151669, 8192),
            (512, 2048, 176384, 151669, 8193),
            (512, 2048, 176384, 0, 32),
            (512, 2048, 99, 0, 33),  # No tiles to skip.
            (512, 2048, 176384, -1, 256),
        ):
            self.assertFalse(d1_pruning.supports_d1_projection(*shape), shape)

    def test_single_plan_requires_an_exact_live_d1_group(self):
        # Identical graph shapes can represent different live batches.
        rows = 512
        logits, stats = _row_stats(rows)
        for widths, depth, kv_len in (
            ((512,), 2, 2),
            ((256, 256), 1, 1),
            ((508,), 1, 1),
            ((512,), 1, 0),
        ):
            with self.subTest(widths=widths, depth=depth, kv_len=kv_len):
                batch = _batch(widths, depth)
                batch.reqs[0].kv.kv_committed_len = 7 + kv_len
                # Only an exact single D1 graph is ready for this model bucket.
                plans = D1ProjectionPlans()
                plans.graphs[((rows,), (1,))] = Mock()
                output = _output(rows, depth, plans=plans)
                full = Mock(return_value=(logits, stats))
                with _projection_module(fused_trie_head_project=full):
                    output.beam_projection.resolve(output, batch, weight_epoch=7)
                full.assert_called_once()
                self.assertEqual(len(full.call_args.args[0]), rows)
                self.assertEqual(full.call_args.kwargs["vocab_size"], 8)
                self.assertEqual(full.call_args.kwargs["token_start"], 151669)
                self.assertEqual(full.call_args.kwargs["codebook_size"], 8192)
                self.assertIsNone(output.beam_projection)
                live = sum(widths)
                torch.testing.assert_close(output.next_token_logits, logits[:live])
                torch.testing.assert_close(output.beam_tile_stats, stats[:live])

    def test_only_beam_graph_capture_defers_k1(self):
        with (
            envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(None),
            patch.object(
                d1_pruning.graph, "supports_conditional_graphs", return_value=True
            ),
            patch(_HEAD + ".get_cuda_version", return_value=(12, 8)),
            patch(_HEAD + ".get_is_capture_mode", return_value=True) as capture,
        ):
            p = _output(512, meta=True).beam_projection
            args = p.hidden, p.weight, p.depths, p.processor
            with envs.SGLANG_ENABLE_BEAM_DECODE_GRAPH.override(False):
                self.assertIsNone(p.maybe_defer(*args))
                coordinator = beam_coordinator(SimpleNamespace(device="cpu"))
                with self.assertLogs(
                    "sglang.srt.beam_search.coordinator", "WARNING"
                ) as logs:
                    coordinator.prepare_d1_pruning(None)
                self.assertIn("SGLANG_ENABLE_BEAM_DECODE_GRAPH", logs.output[0])
            with envs.SGLANG_ENABLE_BEAM_DECODE_GRAPH.override(True):
                capture.return_value = False
                self.assertIsNone(p.maybe_defer(*args))
                capture.return_value = True
                self.assertIsNotNone(p.maybe_defer(*args))
                # SM120 can defer a 2048-row single request, but a larger
                # bucket or two fixed-width groups must keep K1 in the model.
                for fixed, rows in (
                    (None, 2048),
                    (None, 2049),
                    (2000, 4000),
                    (512, 1024),
                ):
                    p = _output(rows, meta=True).beam_projection
                    args = p.hidden, p.weight, p.depths, p.processor
                    with envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.override(fixed):
                        for major in (9, 10, 12):
                            with patch(
                                "torch.cuda.get_device_capability",
                                return_value=(major, 0),
                            ):
                                deferred = p.maybe_defer(*args)
                                self.assertEqual(
                                    deferred is not None,
                                    major != 12 or rows == 2048,
                                    (major, fixed, rows),
                                )

    def test_batch_projection_collects_only_d1_frontiers(self):
        widths, depths = (512, 2000, 1024, 512), (2, 1, 2, 1)
        batch = _batch(widths, depths)
        groups = [batch.reqs[i].beam_group for i in (1, 3)]
        plans = Mock()
        projection = _output(sum(widths), meta=True, plans=plans).beam_projection
        self.assertIs(projection._try_prune(batch, 42), plans.project.return_value)
        plans.project.assert_called_once_with(
            projection.hidden,
            projection.weight,
            projection.token_start,
            widths,
            depths,
            [g.trie_prefix_codes for g in groups],
            [g.frontier_cum_logprobs for g in groups],
            42,
        )

    def test_admission_bounds_and_capture_layouts(self):
        geo = (176384, 151669, 8192, 9)
        self.assertFalse(admit_batch((512, 2000), (1, 2), *geo))
        self.assertTrue(admit_batch((2000, 512), (1, 2), *geo))
        self.assertFalse(admit_batch((512, 512), (1, 2), *geo))
        self.assertTrue(admit_batch((512, 512), (1, 1), *geo))
        self.assertFalse(admit_batch((512, 2000), (2, 2), *geo))
        sizes = {512, 1024, 2000, 2512}
        singles = [((2000,), (1,)), ((1024,), (1,)), ((512,), (1,))]
        self.assertEqual(list(capture_layouts(sizes, None, 12)), singles)
        for major in (9, 10):
            auto = list(capture_layouts(sizes, None, major))
            self.assertEqual(auto[:3], singles)
            self.assertIn(((2000, 512), (1, 2)), auto)
            self.assertIn(((512, 2000), (2, 1)), auto)
            self.assertIn(((512, 512), (1, 1)), auto)
            self.assertNotIn(((1024, 1024), (1, 1)), auto)
            fixed = list(capture_layouts(sizes, 512, major))
            self.assertEqual(fixed[:2], [((512,), (1,)), ((512, 512), (1, 1))])
            self.assertTrue(all(set(ws) == {512} for ws, _ in fixed))
        self.assertFalse(
            d1_pruning.graph.supports_layout(
                (512, 512), (1, 1), 2048, 176384, 151669, 8192, 12
            )
        )

    def test_batch_projection_rejects_incomplete_or_ineligible_layouts(self):
        widths = (512, 1024)
        plans = Mock()
        projection = _output(sum(widths), meta=True, plans=plans).beam_projection
        batch = _batch(widths, (1, 2))
        self.assertIsNone(_output(sum(widths)).beam_projection._try_prune(batch, 42))
        # Make a plan available so the layout guards must reject each input.
        self.assertIsNone(projection._try_prune(_batch(widths, 2), 42))
        entry = batch.beam_tail.entries[1]
        for change in (dict(leader_idx=0), dict(start=513), dict(end=1537)):
            batch.beam_tail.entries[1] = entry._replace(**change)
            self.assertIsNone(projection._try_prune(batch, 42), change)
        batch.beam_tail.entries[1] = entry
        batch.seq_lens = batch.seq_lens[:-1]
        self.assertIsNone(projection._try_prune(batch, 42))
        plans.project.assert_not_called()

    def test_runner_cleanup_releases_plans(self):
        from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
            BeamDecodeCudaGraphRunner,
            BeamGraphInputs,
        )
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        # Exercise the beam runner's real initialization without allocating
        # model buffers or capturing a forward on this CPU test.
        def init_decode(runner, model_runner):
            runner.model_runner = model_runner

        with (
            envs.SGLANG_ENABLE_BEAM_D1_PRUNING.override(True),
            patch.object(BeamGraphInputs, "create", return_value=None),
            patch.object(DecodeCudaGraphRunner, "__init__", init_decode),
        ):
            runner = BeamDecodeCudaGraphRunner(SimpleNamespace(capture_tail_hooks=[]))
        a, b = _output(1024), _output(2048)
        runner._run_capture_tail_hooks(a, None, 1024)
        self.assertIsNone(a.beam_projection.plans)
        runner._capturing_beam_graph = True
        runner._run_capture_tail_hooks(a, None, 1024)
        runner._run_capture_tail_hooks(b, None, 2048)
        self.assertIs(a.beam_projection.plans, b.beam_projection.plans)
        self.assertEqual(runner.d1_plans.rows, {1024, 2048})
        del a, b
        self.assertIsNone(runner.d1_plans)

    def test_prepared_batch_lifecycle(self):
        # The two singles take priority. The budget excludes the all-D1
        # pair, while only the larger D1 group meets the savings threshold.
        a, b = ((2000, 512), (1, 2)), ((512, 2000), (2, 1))
        singles = [((2000,), (1,)), ((512,), (1,))]
        metadata = SimpleNamespace(codebook_size=8192)
        plans = D1ProjectionPlans()
        for rows in (512, 2000, 2512):
            p = _output(rows, meta=True, plans=plans).beam_projection
            plans.record(p)
        budget = d1_pruning.graph.workspace_bytes(*a, 2048, 176384, 151669, 8192, 9)
        opts = dict(fixed=None, budget_bytes=budget)

        def replay(layout, epoch=8):
            return p._try_prune(_batch(*layout), epoch)

        with (
            patch.dict(
                "sys.modules",
                {"cutlass.base_dsl.common": SimpleNamespace(DSLBaseError=ValueError)},
            ),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_stream") as stream,
            patch.object(planning, "D1Workspace") as workspace,
            patch.object(planning, "D1ProjectionGraph"),
            patch.object(planning, "BatchD1ProjectionGraph") as build,
        ):
            workspace.return_value = SimpleNamespace(
                nbytes=budget, stream=stream.return_value
            )
            first, left, right = Mock(), Mock(), Mock()
            build.side_effect = [first, left, right]
            plans.prepare(metadata, 7, max_graphs=3, **opts)
            self.assertEqual(list(plans.graphs), [*singles, a])
            workspace.assert_called_once_with(p.weight, budget)
            plans.prepare(metadata, 8, **opts)
            self.assertEqual(list(plans.graphs), [*singles, a, b])
            for _ in range(2):
                self.assertIs(replay(a), left.replay.return_value)
                self.assertIs(replay(b), right.replay.return_value)
            self.assertIsNone(replay((b[0], a[1])))
            self.assertIsNone(replay(a, epoch=7))
            stream.return_value = object()
            self.assertIsNone(replay(a))
            self.assertEqual(left.replay.call_count, 2)
            self.assertEqual(build.call_count, 3)
            # A failure after a successful capture must discard the whole set.
            for error in (RuntimeError, AssertionError):
                build.side_effect = [Mock(), error("capture failed")]
                plans.prepare(metadata, 9, **opts)
                self.assertFalse(plans.graphs)
                self.assertIsNone(plans.workspace)

    def test_weight_update_invalidates_every_layout_before_writes(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        plans = D1ProjectionPlans()
        plans.graphs.update({((1024,), (1,)): Mock(), ((512, 512), (1, 1)): Mock()})
        plans.epoch = 7
        plans.workspace = Mock()
        runner = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(d1_plans=plans),
            weight_update_epoch=7,
            model_context=Mock(),
        )
        ModelRunner.weight_update_scope(runner)
        self.assertEqual(runner.weight_update_epoch, 8)
        self.assertFalse(plans.graphs)
        self.assertIsNone(plans.workspace)
        self.assertIsNone(plans.epoch)

    def test_full_k1_oom_uses_chunked_normalizer(self):
        output = _output(512, depth=2)
        batch = _batch((508,), depth=2)
        full = Mock(side_effect=torch.cuda.OutOfMemoryError)
        norm = torch.arange(512).view(-1, 1)
        chunked = SimpleNamespace(logits=norm.float(), tile_stats=None, normalizer=norm)
        with (
            _projection_module(fused_trie_head_project=full),
            patch(_HEAD + "._chunked_projection", return_value=chunked) as retry,
        ):
            output.beam_projection.resolve(output, batch, weight_epoch=7)
        retry.assert_called_once()
        self.assertIsNone(output.beam_projection)
        self.assertIsNone(output.beam_tile_stats)
        torch.testing.assert_close(output.beam_normalizer, norm[:508])

    def test_mega_decline(self):
        for depths, selected, chunked in (
            ((1,), {0}, False),
            ((1,), set(), False),
            ((1, 1, 1), {0, 2}, False),
            ((1, 1, 1), {0, 2}, True),
            ((1, 2, 1), {0, 2}, False),
        ):
            with self.subTest(depths=depths, selected=selected, chunked=chunked):
                widths = (512,) if len(depths) == 1 else (512, 1024, 512)
                self._check_mega_decline(widths, depths, selected, chunked=chunked)

    def _check_mega_decline(self, widths, depths, selected, *, chunked):
        n, rows = len(widths), sum(widths)
        batch = _batch(widths, depths)
        output = _output(rows, plans=Mock())
        projection = output.beam_projection
        group = batch.reqs[0].beam_group
        projector = projection.plans
        logits, stats = _row_stats(rows)
        # Distinguish the original projection from the fallback by sign.
        original = (-logits, -stats)
        projector.project.return_value = original
        projection.resolve(output, batch, weight_epoch=7)
        if n == 1:
            projector.project.assert_called_once_with(
                projection.hidden,
                projection.weight,
                projection.token_start,
                widths,
                depths,
                [group.trie_prefix_codes],
                [group.frontier_cum_logprobs],
                7,
            )
        self.assertIs(output.beam_projection, projection)
        capture_pre_sample_logits(
            batch, SimpleNamespace(positions=torch.arange(rows)), output
        )
        self.assertIs(output.beam.tile_stats, original[1])

        norm = logits + 1
        full = SimpleNamespace(
            logits=logits,
            tile_stats=None if chunked else stats,
            normalizer=norm if chunked else None,
        )
        merge = Mock(return_value=norm)
        coordinator = beam_coordinator(SimpleNamespace(device="cpu"), trie=Mock())
        cache = coordinator._trie_selection_graph_cache = Mock()
        cache.select.return_value = (Mock(), Mock())
        with (
            patch.object(
                DeferredTrieProjection, "full", return_value=full
            ) as reproject,
            _projection_module(merge_tile_stats=merge),
            patch.object(
                BeamCoordinator, "_mega_select_decode", return_value=selected
            ) as mega,
            patch.object(BeamCoordinator, "_apply_survivors") as apply,
        ):
            coordinator.select_and_relay_decode(batch, output)
        mega.assert_called_once()
        self.assertIsNone(output.beam_projection)
        self.assertIsNone(output.beam.tile_stats)
        if len(selected) == n:
            reproject.assert_not_called()
            merge.assert_not_called()
            cache.select.assert_not_called()
            apply.assert_not_called()
            return

        # Exactly one group declined. D2 already has complete statistics.
        (i,) = set(range(n)) - selected
        if depths[i] == 1:
            reproject.assert_called_once()
        else:
            reproject.assert_not_called()
            logits, stats = original
        if chunked:
            merge.assert_not_called()
        else:
            merge.assert_called_once_with(stats)
        entry = batch.beam_tail.entries[i]
        apply.assert_called_once()
        self.assertIs(apply.call_args.args[0], entry.group)
        cache.select.assert_called_once()
        _, group, pieces, normalizers, _ = cache.select.call_args.args
        self.assertIs(group, entry.group)
        idx = [i, *range(n + entry.start, n + entry.end)]
        torch.testing.assert_close(torch.cat(pieces), logits[idx])
        torch.testing.assert_close(torch.cat(normalizers), norm[idx])
        torch.testing.assert_close(output.next_token_logits, logits[:n])


if __name__ == "__main__":
    unittest.main()
