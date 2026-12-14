"""Production relay regressions for opt-in beam diagnostics."""

import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.logits_capture import BeamLogitsCapture
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Leader(SimpleNamespace):
    """BeamGroup keeps a weak reference to this request."""


class _Model:
    hf_config = SimpleNamespace()
    model_path = ""
    revision = None
    is_draft_model = False
    vocab_size = 32


def _coordinator(*, trie=True):
    constraint = (
        BeamTrieConstraint(
            TrieOutputHeadConfig("", 2, 4, 3),
            torch.ones(4, dtype=torch.bool),
            torch.ones(4, 4, dtype=torch.bool),
            torch.ones(16, 4, dtype=torch.bool),
            None,
            (4, 16, 64),
        )
        if trie
        else None
    )
    pool = SimpleNamespace(device="cpu", req_to_token=torch.arange(8).reshape(2, 4))
    return BeamCoordinator(
        model_config=_Model,
        spec_algorithm=None,
        dllm_enabled=False,
        max_req_len=64,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=None,
        tree_cache=None,
        future_map=SimpleNamespace(stash=lambda rows, payload: None),
        trie_constraint=constraint,
    )


def _run(coordinator, *, compact_head=False):
    """Execute real D1, D2 and D3 selection, reparenting and deferred completion."""
    trie = coordinator.trie_constraint is not None
    group = BeamGroup(beam_width=2, max_new_tokens=3, device_history=trie)
    if trie:
        group.trie_prefix_codes = torch.empty(1, 0, dtype=torch.int64)
    leader = _Leader(
        rid="same/rid",
        origin_input_ids=[1],
        beam_group=group,
        output_ids=[],
        to_finish=None,
        kv=ReqKvInfo(req_pool_idx=0, kv_committed_len=1, kv_allocated_len=1),
        finish_outside_step=lambda reason: None,
    )
    group.prompt_len = 1
    group.leader = leader
    coordinator._num_live_groups += 1
    storage = SimpleNamespace(
        requests=coordinator.req_to_token_pool,
        take_rows=lambda count: [1],
        release_rows=lambda rows: None,
        free_tokens=lambda tokens: None,
    )
    d1 = torch.zeros(1, 32)
    d1[0, 2:4] = torch.tensor([6.0, 1.0])
    d2 = torch.zeros(2, 32)
    d2[:, 6:10] = torch.tensor([4.0, 3.0, 2.0, 1.0])
    d3 = torch.zeros(2, 32)
    d3[:, 10] = 3
    with patch(
        "sglang.srt.beam_search.coordinator.kv_storage_of", return_value=storage
    ):
        coordinator.select_leader_prefill(
            leader, 0, SimpleNamespace(beam=BeamLogitsCapture(leader_logits=d1)), tick=1
        )
        coordinator.commit_prefill(leader, up_to_tick=1)
        for tick, scores in enumerate((d2, d3), start=2):
            leader.kv.allocate_decode(1)
            batch = SimpleNamespace(
                beam_tail=BeamTail(1, [BeamTailEntry(group, 0, 0, 1)]),
                forward_iter=tick,
            )
            if compact_head:
                start = 2 + (tick - 1) * 4
                maxima = scores.amax(dim=1)
                log_sums = (scores - maxima[:, None]).logsumexp(dim=1)
                norm = torch.stack((maxima, log_sums), dim=1)
                scores = scores[:, start : start + 4]
                capture = BeamLogitsCapture(
                    scores[:1],
                    scores[1:],
                    leader_normalizer=norm[:1],
                    tail_normalizer=norm[1:],
                )
            else:
                capture = BeamLogitsCapture(scores[:1], scores[1:])
            coordinator.select_and_relay_decode(batch, SimpleNamespace(beam=capture))
            coordinator.commit_decode([leader], tick)
    return [
        (tuple(result.tokens), result.cum_logprob) for result in group.final_results
    ]


class TestBeamDiagnostics(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(envs.SGLANG_BEAM_FIRST_LEVEL_MODE.override("native"))
        self.enterContext(envs.SGLANG_BEAM_DIAGNOSTIC_DUMP_DIR.override(""))
        self.enterContext(envs.SGLANG_BEAM_TRACE_DIAGNOSTICS.override(False))
        self.enterContext(envs.SGLANG_BEAM_RESET_TELEMETRY_ON_READ.override(False))

    def test_plain_beam_dump(self):
        """Plain beam must finish both this request and the next without trie state."""
        expected = _run(_coordinator(trie=False))
        with (
            tempfile.TemporaryDirectory() as directory,
            envs.SGLANG_BEAM_DIAGNOSTIC_DUMP_DIR.override(directory),
        ):
            coordinator = _coordinator(trie=False)
            for _ in range(2):
                self.assertEqual(_run(coordinator), expected)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_d2_gap_full_frontier(self):
        """W+1 can be a parent's third child, outside the local top two."""
        with (
            tempfile.TemporaryDirectory() as directory,
            envs.SGLANG_BEAM_DIAGNOSTIC_DUMP_DIR.override(directory),
        ):
            expected = _run(_coordinator())
            _run(_coordinator(), compact_head=True)
            dense, compact = [
                torch.load(path, weights_only=True)
                for path in Path(directory).glob("*.pt")
            ]
        d1 = torch.zeros(32)
        d1[2:4] = torch.tensor([6.0, 1.0])
        d2 = torch.zeros(32)
        d2[6:10] = torch.tensor([4.0, 3.0, 2.0, 1.0])
        roots = d1.log_softmax(0)[2:4]
        children = d2.log_softmax(0)[6:10]
        scores = (
            torch.stack([a + b for a in roots for b in children])
            .sort(descending=True)
            .values
        )
        for dump in (dense, compact):
            self.assertEqual(dump["d2_num_valid_pairs"], 8)
            torch.testing.assert_close(
                dump["d2_all_valid_cum_scores"].sort(descending=True).values, scores
            )
            self.assertAlmostEqual(
                dump["d2_rank_w_plus_1_score"], scores[2].item(), places=5
            )
            self.assertAlmostEqual(dump["d2_gap_w_w_plus_1"], 1.0, places=5)
            self.assertEqual(dump["d2_selection_path"], "eager")
            self.assertEqual(
                dump["d3_final_tokens"], [list(tokens) for tokens, _ in expected]
            )

    def test_compact_fallback_records_d1(self):
        """A native fallback for R >= W must still record D1 and isolate each RID."""
        with (
            tempfile.TemporaryDirectory() as directory,
            envs.SGLANG_BEAM_DIAGNOSTIC_DUMP_DIR.override(directory),
            envs.SGLANG_BEAM_FIRST_LEVEL_MODE.override("compact_d2"),
        ):
            coordinator = _coordinator()
            for _ in range(2):
                _run(coordinator)
            with (
                patch("torch.distributed.is_available", return_value=True),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_rank", return_value=1),
            ):
                other_rank = _coordinator()
            _run(other_rank)
            files = list(Path(directory).iterdir())
            self.assertEqual(len(files), 3)
            bundles = [torch.load(path, weights_only=True) for path in files]
            self.assertCountEqual([b["rank"] for b in bundles], [0, 0, 1])
            for bundle in bundles:
                self.assertEqual(bundle["d1_tokens"].tolist(), [2, 3])
            counts = coordinator.diagnostics.snapshot()["counts"]
            self.assertEqual(counts["prefill.native.reqs"], 2)
            self.assertEqual(counts["d1.finite_rows"], 4)

    def test_dump_io_failure_is_nonfatal(self):
        """A path that cannot be created must not stop the next request either."""
        expected = _run(_coordinator())
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory, "occupied")
            file.write_text("keep")
            with envs.SGLANG_BEAM_DIAGNOSTIC_DUMP_DIR.override(str(file)):
                coordinator = _coordinator()
            with self.assertLogs("sglang.srt.beam_search.diagnostics", level="WARNING"):
                for _ in range(2):
                    self.assertEqual(_run(coordinator), expected)
            self.assertEqual(file.read_text(), "keep")
            self.assertEqual(
                coordinator.diagnostics.snapshot()["counts"]["dump.failures"], 2
            )

    def test_dump_preserves_selection_dispatch(self):
        """The collector must let a usable selection cache serve D2 and D3."""

        def replay(coordinator, group, pieces, normalizers, tick):
            scores, tokens = coordinator.group_topk_logprobs(group, pieces, normalizers)
            return coordinator.select_group(group, scores, tokens, tick)

        expected = _run(_coordinator())
        with (
            tempfile.TemporaryDirectory() as directory,
            envs.SGLANG_BEAM_DIAGNOSTIC_DUMP_DIR.override(directory),
        ):
            coordinator = _coordinator()
            coordinator._trie_selection_graph_cache = SimpleNamespace(select=replay)
            self.assertEqual(_run(coordinator), expected)
            (path,) = Path(directory).glob("*.pt")
            dump = torch.load(path, weights_only=True)
            self.assertEqual(dump["d2_selection_path"], "graph_replays")
            self.assertEqual(dump["d3_selection_path"], "graph_replays")

    def test_snapshot_is_local_nonblocking_and_windowed(self):
        """Poll only completed events. Resets must include selection graph counts."""
        self.assertIsNone(_coordinator().diagnostics)
        with envs.SGLANG_BEAM_TRACE_DIAGNOSTICS.override(True):
            first = _coordinator().diagnostics
            second = _coordinator().diagnostics
        batch = SimpleNamespace(
            device="cuda",
            reqs=[
                SimpleNamespace(
                    beam_group=SimpleNamespace(num_generated=1), rid="leader"
                )
            ],
            qrp_fused_prefill_plan=None,
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
        )
        cache = SimpleNamespace(captures=1, replays=4)
        start = SimpleNamespace(record=lambda: None, elapsed_time=lambda event: 2.5)
        end = SimpleNamespace(record=lambda: None, query=lambda: False)
        with (
            patch("torch.cuda.Event", side_effect=[start, end, start, end]),
            patch("torch.cuda.nvtx.range", return_value=nullcontext()),
            patch(
                "torch.cuda.synchronize", side_effect=AssertionError("blocking read")
            ),
            patch(
                "torch.cuda.reset_peak_memory_stats",
                side_effect=AssertionError("global reset"),
            ),
        ):
            with first.span(batch, "model_forward") as event:
                pass
            first.record_forward(batch, True, event)
            initial = first.snapshot(cache)
            self.assertEqual(initial["pending_gpu_spans"], 1)
            self.assertEqual(initial["trace_events"], [])
            self.assertEqual(second.snapshot()["counts"], {})
            end.query = lambda: True
            complete = first.snapshot(cache)
            self.assertEqual(complete["trace_events"][0]["gpu_ms"], 2.5)
            self.assertEqual(complete["counts"]["model.decode.graph_hits"], 1)
            self.assertEqual(first.snapshot(cache, reset_after=True), complete)
            cache.replays += 1
            current = first.snapshot(cache)
            self.assertEqual(current["counts"], {})
            self.assertEqual(current["trace_events"], [])
            self.assertEqual(current["selection_graph_captures"], 0)
            self.assertEqual(current["selection_graph_replays"], 1)

            # A span still in flight when the window closes must be reported
            # as discarded. It cannot silently leak into the next window.
            end.query = lambda: False
            with first.span(batch, "model_forward"):
                pass
            self.assertEqual(first.snapshot(cache)["discarded_gpu_spans"], 0)
            closed = first.snapshot(cache, reset_after=True)
            self.assertEqual(closed["discarded_gpu_spans"], 1)
            end.query = lambda: True
            following = first.snapshot(cache)
            self.assertEqual(following["pending_gpu_spans"], 0)
            self.assertEqual(following["trace_events"], [])


if __name__ == "__main__":
    unittest.main()
