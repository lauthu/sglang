"""Unit tests for the out-of-tree SID beam-search scheduler plugin (`sid_scheduler`)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_PLUGIN_SRC = (
    Path(__file__).resolve().parents[4]
    / "examples"
    / "runtime"
    / "sid_scheduler_plugin"
    / "src"
)
if str(_PLUGIN_SRC) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_SRC))

import sglang_sid_scheduler_plugin as sid_plugin
from sglang_sid_scheduler_plugin import hooks as sid_hooks


def _sid_req(
    rid: str,
    *,
    prompt_len: int = 256,
    beam_width: int = 256,
    max_new_tokens: int = 3,
    num_generated: int = 1,
    wait_entry_time: float = 0.0,
    retired: bool = False,
    stop_tokens: tuple[int, ...] = (),
):
    group = SimpleNamespace(
        beam_width=beam_width,
        max_new_tokens=max_new_tokens,
        num_generated=num_generated,
        prompt_len=prompt_len,
        retired=retired,
        stop_token_ids=torch.tensor(stop_tokens, dtype=torch.int64),
        launch_complete=lambda: num_generated >= max_new_tokens,
    )
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=[100] * prompt_len,
        prefix_len=0,
        beam_group=group,
        finished=lambda: False,
        time_stats=SimpleNamespace(wait_queue_entry_time=wait_entry_time),
    )


def _ordinary_req(rid: str, *, prompt_len: int = 256):
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=[100] * prompt_len,
        prefix_len=0,
        beam_group=None,
        finished=lambda: False,
        time_stats=SimpleNamespace(wait_queue_entry_time=0.0),
    )


def _batch(reqs, *, prefill_only: bool = False):
    return SimpleNamespace(
        reqs=list(reqs),
        is_empty=lambda: len(reqs) == 0,
        is_prefill_only=prefill_only,
        batch_is_full=False,
    )


def _fake_scheduler(
    *,
    waiting_reqs=(),
    chunked_req=None,
    max_graph_rows: int = 2048,
    require_mlp_sync: bool = False,
):
    from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
        BeamDecodeCudaGraphRunner,
    )

    graph_runner = BeamDecodeCudaGraphRunner.__new__(BeamDecodeCudaGraphRunner)
    graph_runner._beam_graph_inputs = SimpleNamespace(
        can_capture=lambda sz: sz % 256 == 0
    )
    graph_runner.capture_bs = [1, 256, 512, 768, 1024, 1536, max_graph_rows]
    return SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(decode_cuda_graph_runner=graph_runner)
        ),
        token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: 500_000),
        max_total_num_tokens=600_000,
        req_to_token_pool=SimpleNamespace(available_size=lambda: 3_500, size=4_112),
        chunked_req=chunked_req,
        waiting_queue=list(waiting_reqs),
        require_mlp_sync=require_mlp_sync,
        running_batch=_batch([]),
        prefill_admission_no_token=False,
    )


class TestSidSchedulerPlugin(CustomTestCase):
    def setUp(self):
        self._saved_mode = sid_plugin.STATE.mode
        self._saved_budget = sid_plugin.STATE.wait_budget_ms
        self._saved_enable_budget = sid_plugin.STATE.enable_wait_budget
        self._saved_soft_cap = sid_plugin.STATE.soft_batch_cap_rows
        self._saved_aging = sid_plugin.STATE.aging_tokens_per_ms
        sid_plugin.STATE._cached_max_beam_graph_rows = None
        sid_plugin.STATE.reset()

    def tearDown(self):
        sid_plugin.STATE.mode = self._saved_mode
        sid_plugin.STATE.wait_budget_ms = self._saved_budget
        sid_plugin.STATE.enable_wait_budget = self._saved_enable_budget
        sid_plugin.STATE.soft_batch_cap_rows = self._saved_soft_cap
        sid_plugin.STATE.aging_tokens_per_ms = self._saved_aging
        sid_plugin.STATE._cached_max_beam_graph_rows = None
        sid_plugin.STATE.reset()

    def test_graph_guard_caps_admission_at_captured_beam_graph_ceiling(self):
        """Admitting a 9th 256-beam group past a 2,048-row graph ceiling spills
        the entire decode batch into eager Python fallback; get_num_allocatable_reqs
        must clamp admission to the remaining captured beam-graph capacity."""
        sid_plugin.STATE.mode = "graph_guard"
        running = _batch(
            [_sid_req(f"run-{i}", num_generated=1) for i in range(6)]
        )  # 1,536 active rows
        already_admitted = [_sid_req("adm-0", num_generated=0)]  # +256 rows -> 1,792
        sched = _fake_scheduler(max_graph_rows=2048)

        # Native row pool would allow 10 groups, but only 1 more 256-row group fits <= 2,048
        # alongside `already_admitted` (1 + 1 = 2 total items in adder.can_run_list).
        allowed = sid_plugin.around_get_num_allocatable_reqs(
            lambda *args, **kwargs: 10,
            sched,
            6,
            256,
            running_batch=running,
            admitted_reqs=already_admitted,
        )
        self.assertEqual(allowed, 2)

        # Even if waiting request exceeded wait_budget_ms, _should_defer_prefill must
        # still defer when active_rows (2,048) is already at max_graph_rows.
        full_running = _batch([_sid_req(f"r-{i}", num_generated=1) for i in range(8)])
        old_waiter = _sid_req("wait-0", wait_entry_time=1.0)
        sched_full = _fake_scheduler(waiting_reqs=[old_waiter], max_graph_rows=2048)
        defer = sid_plugin.around_should_defer_prefill(
            lambda *args, **kwargs: False, sched_full, full_running
        )
        self.assertTrue(defer)
        self.assertEqual(sid_plugin.STATE.counts["graph_guard.defer_at_cap"], 1)

    def test_finish_ratio_and_soft_cap_defer_within_budget_and_yield_at_budget(self):
        """Finishing D3 cohorts (rem_steps == 1) and saturated D2 cohorts
        (>= soft_batch_cap_rows) defer fresh prefills, while small D2 cohorts
        co-batch immediately and aged waiters (>= W) override deferral."""
        import time
        from unittest.mock import patch

        sid_plugin.STATE.mode = "graph_guard"
        sid_plugin.STATE.wait_budget_ms = 20.0
        sid_plugin.STATE.soft_batch_cap_rows = 768
        fixed_now = 1_000.0
        sched = _fake_scheduler(
            waiting_reqs=[_sid_req("w0", wait_entry_time=fixed_now - 0.001)]
        )

        with patch.object(sid_hooks.time, "perf_counter", return_value=fixed_now):
            # 1. Small cohort at D2 (256 rows, rem_steps=2 -> finish_ratio=0.0): allows co-batching
            d2_small = _batch([_sid_req("r0", num_generated=1)])
            self.assertFalse(
                sid_plugin.around_should_defer_prefill(
                    lambda *a, **kw: False, sched, d2_small
                )
            )

            # 2. Cohort at D3 (256 rows, rem_steps=1 -> finish_ratio=1.0) with fresh waiter: defers
            d3_finishing = _batch([_sid_req("r0", num_generated=2)])
            self.assertTrue(
                sid_plugin.around_should_defer_prefill(
                    lambda *a, **kw: False, sched, d3_finishing
                )
            )

            # 3. Same D3 cohort when waiter has already waited 19 ms (+3.4 ms step >= 20 ms W): yields
            aged_sched = _fake_scheduler(
                waiting_reqs=[_sid_req("w_aged", wait_entry_time=fixed_now - 0.019)]
            )
            self.assertFalse(
                sid_plugin.around_should_defer_prefill(
                    lambda *a, **kw: False, aged_sched, d3_finishing
                )
            )

            # 4. Saturated D2 cohort (3 x 256 = 768 rows >= soft_cap) with fresh waiter: defers
            d2_saturated = _batch(
                [_sid_req(f"r{i}", num_generated=1) for i in range(3)]
            )
            self.assertTrue(
                sid_plugin.around_should_defer_prefill(
                    lambda *a, **kw: False, sched, d2_saturated
                )
            )

            # 5. Offline throughput mode (`enable_wait_budget=False`) keeps draining saturated
            # cohorts even when aged waiters exceed W, forming full prefill waves behind D3.
            sid_plugin.STATE.enable_wait_budget = False
            self.assertTrue(
                sid_plugin.around_should_defer_prefill(
                    lambda *a, **kw: False, aged_sched, d3_finishing
                )
            )
            self.assertTrue(
                sid_plugin.around_should_defer_prefill(
                    lambda *a, **kw: False, aged_sched, d2_saturated
                )
            )

    def test_aging_sjf_prevents_hol_blocking_without_starving_long_prompts(self):
        """Short 256-token SID prompts bypass newly arrived 2,048-token prompts,
        while a 2,048-token prompt that waited > 19 ms overtakes a fresh 256-token prompt."""
        import time
        from unittest.mock import patch

        sid_plugin.STATE.mode = "graph_guard"
        sid_plugin.STATE.aging_tokens_per_ms = 96.0
        policy_self = SimpleNamespace(enable_priority_scheduling=False)
        fixed_now = 1_000.0

        with patch.object(sid_hooks.time, "perf_counter", return_value=fixed_now):
            long_fresh = _sid_req(
                "long-fresh", prompt_len=2048, wait_entry_time=fixed_now - 0.001
            )
            short_fresh = _sid_req(
                "short-fresh", prompt_len=256, wait_entry_time=fixed_now - 0.0005
            )
            ordered = sid_plugin.around_calc_priority(
                lambda _self, waiting, *a, **kw: list(waiting),
                policy_self,
                [long_fresh, short_fresh],
            )
            self.assertEqual([r.rid for r in ordered], ["short-fresh", "long-fresh"])

            # After 20 ms of waiting: 2048 - 96 * 20 = 128 < 256 -> long overtakes fresh short!
            long_aged = _sid_req(
                "long-aged", prompt_len=2048, wait_entry_time=fixed_now - 0.020
            )
            ordered_aged = sid_plugin.around_calc_priority(
                lambda _self, waiting, *a, **kw: list(waiting),
                policy_self,
                [short_fresh, long_aged],
            )
            self.assertEqual([r.rid for r in ordered_aged], ["long-aged", "short-fresh"])

    def test_mixed_or_ordinary_batches_delegate_unchanged(self):
        """Batches containing ordinary non-beam requests or stop-token beam groups
        must bypass SID deferral and aging-SJF reordering completely."""
        sid_plugin.STATE.mode = "graph_guard"
        mixed_running = _batch(
            [_sid_req("b0", num_generated=2), _ordinary_req("ord0")]
        )
        sched = _fake_scheduler(waiting_reqs=[_sid_req("w0")])
        sentinel = []
        res = sid_plugin.around_should_defer_prefill(
            lambda *a, **kw: (sentinel.append("called") or False), sched, mixed_running
        )
        self.assertFalse(res)
        self.assertEqual(sentinel, ["called"])

        policy_self = SimpleNamespace(enable_priority_scheduling=False)
        mixed_waiting = [_ordinary_req("ord-long", prompt_len=2048), _sid_req("sid-short", prompt_len=256)]
        ordered = sid_plugin.around_calc_priority(
            lambda _self, waiting, *a, **kw: list(waiting), policy_self, mixed_waiting
        )
        self.assertEqual([r.rid for r in ordered], ["ord-long", "sid-short"])

    def test_pyproject_entrypoint_resolves_to_hooks_register_plugin(self):
        """pyproject.toml [project.entry-points.'sglang.srt.plugins'].sid_scheduler
        must resolve directly to the callable register_plugin in hooks.py."""
        import importlib
        import tomllib

        pyproject = _PLUGIN_SRC.parent / "pyproject.toml"
        meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        ep_spec = meta["project"]["entry-points"]["sglang.srt.plugins"]["sid_scheduler"]
        mod_name, attr_name = ep_spec.split(":")
        fn = getattr(importlib.import_module(mod_name), attr_name)
        self.assertIs(fn, sid_plugin.register_plugin)


if __name__ == "__main__":
    unittest.main()
