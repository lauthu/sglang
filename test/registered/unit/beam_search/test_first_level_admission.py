"""CPU regressions for first-level beam KV and request-row reservations."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _request(rid, *, beam=True):
    req = Req(
        rid,
        "",
        array("q", range(100)),
        SamplingParams(max_new_tokens=7, ignore_eos=True),
    )
    req.refresh_fill_ids()
    if beam:
        group = BeamGroup(beam_width=2, max_new_tokens=3, device_history=True)
        group.reserved_width = 256
        group.transient_fused_extra_slots = 254
        req.beam_group = group
    return req


class _Reservations:
    _num_live_groups = 2
    pending_member_rows = BeamCoordinator.pending_member_rows
    pending_member_rows_of = BeamCoordinator.pending_member_rows_of


class TestFirstLevelAdmission(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())

    def test_disabled_radix_reserves_sibling_slots(self):
        """Two 100-token prompts fit in 600 slots, their 512 siblings do not."""
        tree = MagicMock(disable=True)
        tree.supports_mamba.return_value = False
        tree.evictable_size.return_value = 0
        tree.window_checkpoint_interval.return_value = 0
        allocator = MagicMock(
            page_size=1, pools_share_memory=False, has_window_pool=False
        )
        allocator.available_size.return_value = 600
        allocator.request_slot_reserve.return_value = 0
        allocator.create_prefill_budget.side_effect = lambda cache, **kw: PrefillBudget(
            allocator, cache, **kw
        )
        adder = PrefillAdder(1, tree, allocator, None, 1.0, 1024, 1024)
        first, second = _request("first"), _request("second")
        self.assertEqual(adder.add_one_req(first, False, None), AddReqResult.CONTINUE)
        self.assertEqual(adder.add_one_req(second, False, None), AddReqResult.NO_TOKEN)
        self.assertEqual(adder.can_run_list, [first])
        # Prompt, one allocator page, 256 D2 inputs and two D3 inputs.
        self.assertEqual(adder.rem_total_tokens, 600 - (100 + 1 + 256 + 2))
        ordinary = _request("ordinary", beam=False)
        self.assertEqual(
            adder.add_one_req(ordinary, False, None), AddReqResult.CONTINUE
        )
        self.assertEqual(adder.rem_total_tokens, 600 - 359 - 108)

    @patch(
        "sglang.srt.managers.scheduler.get_parallel",
        return_value=SimpleNamespace(pp_max_micro_batch_size=256),
    )
    def test_priority_preemption_rechecks_reserved_rows(self, _):
        """Freeing one ordinary row may leave a joint D2 group one row short."""
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_priority_preemption = True
        scheduler.request_retirer = None
        scheduler.beam_coordinator = _Reservations()
        batch = SimpleNamespace(
            reqs=[_request("a", beam=False), _request("b", beam=False)],
            batch_is_full=False,
        )
        scheduler.req_to_token_pool = SimpleNamespace(
            available_size=lambda: 256 - len(batch.reqs)
        )

        def preempt(req, retirer):
            batch.reqs.pop()
            return True

        adder = SimpleNamespace(can_run_list=[], preempt_to_schedule=preempt)
        req = _request("joint")
        self.assertFalse(scheduler._can_admit_prefill_rows(req, batch, adder))
        self.assertTrue(scheduler._can_admit_prefill_rows(req, batch, adder))
        # 300 rows already promised plus the new 256 exactly fit.
        batch.batch_is_full = False
        scheduler.enable_priority_preemption = False
        scheduler.req_to_token_pool = SimpleNamespace(available_size=lambda: 556)
        wide = _request("wide")
        wide.beam_group = BeamGroup(
            beam_width=300, max_new_tokens=3, device_history=True
        )
        adder.can_run_list.append(wide)
        self.assertTrue(scheduler._can_admit_prefill_rows(req, batch, adder))


if __name__ == "__main__":
    unittest.main()
