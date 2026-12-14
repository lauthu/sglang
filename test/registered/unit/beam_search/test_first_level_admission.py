"""CPU regressions for first-level beam KV and request-row reservations."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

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
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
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
        req.beam_group = group
    return req


class _Model:
    hf_config = SimpleNamespace()
    model_path = revision = None
    is_draft_model = is_encoder_decoder = False
    vocab_size = 4096


def _make_adder(total, *, disabled=True, running_batch=None, **kwargs):
    tree = MagicMock(disable=disabled)
    tree.supports_swa.return_value = tree.supports_mamba.return_value = False
    tree.evictable_size.return_value = tree.window_checkpoint_interval.return_value = 0
    allocator = MagicMock(
        size=total, page_size=1, pools_share_memory=False, has_window_pool=False
    )
    allocator.available_size.return_value = total
    allocator.request_slot_reserve.return_value = 0
    allocator.create_prefill_budget.side_effect = lambda cache, **kw: PrefillBudget(
        allocator, cache, **kw
    )
    return PrefillAdder(1, tree, allocator, running_batch, 1.0, 8192, 8192, **kwargs)


def _validate_beam(
    adder,
    rid,
    *,
    mode="fused_prefill_pruned",
    prompt=100,
    width=2,
    roots=256,
    pool_size=256,
):
    trie = BeamTrieConstraint(
        TrieOutputHeadConfig("", 100, roots, 3),
        torch.ones(roots, dtype=torch.bool),
        torch.ones((roots, roots), dtype=torch.bool),
        None,
        None,
        (roots, roots**2, roots**3),
    )
    coordinator = BeamCoordinator(
        model_config=_Model,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        dllm_enabled=False,
        max_req_len=4096,
        req_to_token_pool=SimpleNamespace(size=pool_size, device="cpu"),
        token_to_kv_pool_allocator=adder.token_to_kv_pool_allocator,
        tree_cache=adder.tree_cache,
        future_map=None,
        trie_constraint=trie,
        mode=mode,
        fusion_enabled=True,
    )
    req = Req(
        rid,
        "",
        array("q", [1]) * prompt,
        SamplingParams(beam_width=width, max_new_tokens=3, ignore_eos=True, n=1),
    )
    req.refresh_fill_ids()
    incoming = SimpleNamespace(
        session_params=None,
        return_logprob=False,
        return_hidden_states=False,
        return_sampling_mask=False,
        return_routed_experts=False,
    )
    return coordinator, req, coordinator.validate_and_init(req, incoming)


class TestFirstLevelAdmission(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology(page_size=1))

    def test_required_kv_is_the_two_step_budget(self):
        """Optional C2 siblings cannot turn a runnable request into an admission error."""
        for mode, required in (("fused_prefill_pruned", 3853), ("fused_prefill", 4107)):
            for capacity in (required, required + 1, 4096):
                with self.subTest(mode=mode, capacity=capacity):
                    adder = _make_adder(capacity)
                    _, req, error = _validate_beam(
                        adder, "beam", mode=mode, prompt=3848
                    )
                    if capacity <= required:
                        self.assertIn(f"needs up to {required} KV slots", error)
                        self.assertIsNone(req.beam_group)
                    else:
                        self.assertIsNone(error)
                        self.assertEqual(
                            req.beam_group.decode_slot_budget(), required - 3849
                        )
                        self.assertEqual(
                            adder.add_one_req(req, False, None), AddReqResult.CONTINUE
                        )
                        self.assertEqual(adder.rem_total_tokens, capacity - required)

    def test_pruned_siblings_reserve_only_the_batch_shortfall(self):
        """A larger beam's spare rows cannot pay for another group's extra siblings."""
        # W=2,6 and R=4. Two prompts + two pages + 16 decode slots cost 218.
        # Only the first group needs two extra slots. Leave the strict spare slot.
        for capacity in (220, 221):
            with self.subTest(capacity=capacity):
                adder = _make_adder(capacity)
                for width in (2, 6):
                    coordinator, req, error = _validate_beam(
                        adder, str(width), roots=4, width=width
                    )
                    self.assertIsNone(error)
                    self.assertEqual(
                        adder.add_one_req(req, False, None), AddReqResult.CONTINUE
                    )
                self.assertEqual(adder.rem_total_tokens, capacity - 218)
                adder.snapshot_fused_prefill_kv_budget()
                adder.token_to_kv_pool_allocator.available_size.return_value -= 200
                batch = SimpleNamespace(
                    reqs=adder.can_run_list,
                    forward_mode=ForwardMode.EXTEND,
                    input_embeds=None,
                    return_logprob=False,
                    qrp_fused_prefill_plan=None,
                    seq_lens=torch.tensor([100, 100]),
                    seq_lens_cpu=torch.tensor([100, 100]),
                    orig_seq_lens=torch.tensor([100, 100]),
                    extend_lens=[100, 100],
                    prefix_lens=[0, 0],
                    device="cpu",
                    input_ids=torch.ones(200, dtype=torch.long),
                    prefill_input_ids_cpu=None,
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(200).view(2, 100)
                    ),
                    req_pool_indices=torch.arange(2),
                    out_cache_loc=torch.arange(200),
                    extend_num_tokens=200,
                    tree_cache=adder.tree_cache,
                )
                with patch(
                    "sglang.srt.mem_cache.allocation.alloc_token_slots",
                    return_value=torch.arange(200, 208),
                ) as allocate:
                    coordinator.maybe_prepare_fused_prefill(batch, adder)
                fused = capacity == 221
                self.assertEqual(batch.qrp_fused_prefill_plan is not None, fused)
                self.assertEqual(allocate.call_count, int(fused))
                self.assertEqual(batch.extend_num_tokens, 208 if fused else 200)
                self.assertEqual(
                    adder.memory_budget.total_offset, 220 if fused else 218
                )
                self.assertEqual(adder.rem_input_tokens, 8192 - batch.extend_num_tokens)
                self.assertEqual(adder.rem_chunk_tokens, adder.rem_input_tokens)

    def test_disabled_radix_reserves_sibling_slots(self):
        """Two 100-token prompts fit in 600 slots, their 512 siblings do not."""
        adder = _make_adder(600)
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

    def _check_preemption(
        self,
        priorities,
        *,
        victims=(),
        admit=True,
        low_first=False,
        rows=256,
        kv=65536,
        pp_limit=256,
        admitted=(),
        ordinary=False,
    ):
        running = [_request(str(i), beam=False) for i in range(len(priorities))]
        for i, req in enumerate(running):
            req.priority = priorities[i]
            req.kv.req_pool_idx = i
        batch = SimpleNamespace(
            reqs=running, batch_is_full=False, release_req=MagicMock()
        )

        def filter_batch(*, keep_indices):
            batch.reqs = [running[i] for i in keep_indices]

        batch.filter_batch = MagicMock(side_effect=filter_batch)
        adder = _make_adder(
            65536,
            running_batch=batch,
            priority_scheduling_preemption_threshold=10,
        )
        coordinator, candidate, error = _validate_beam(
            adder, "joint", mode="fused_prefill", pool_size=rows
        )
        self.assertIsNone(error)
        if ordinary:
            candidate = _request("ordinary", beam=False)
        candidate.priority = 20
        # This gate precedes init_next_round_input on fresh arrivals.
        candidate.full_untruncated_fill_ids = array("q")
        adder.token_to_kv_pool_allocator.available_size.return_value = kv
        adder.can_run_list.extend(admitted)
        held = sum(r.kv.holds_kv for r in admitted)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_priority_preemption = True
        scheduler.request_retirer = None
        scheduler.beam_coordinator = coordinator
        scheduler.req_to_token_pool = SimpleNamespace(
            available_size=lambda: rows - len(batch.reqs) - held
        )
        with get_context().override_server_args(
            schedule_low_priority_values_first=low_first,
            pp_max_micro_batch_size=pp_limit,
        ):
            allowed = scheduler._can_admit_prefill_rows(candidate, batch, adder)
        self.assertCountEqual(
            [call.args[0] for call in batch.release_req.call_args_list], victims
        )
        self.assertEqual(batch.filter_batch.call_count, int(bool(victims)))
        self.assertEqual(
            batch.reqs, [r for i, r in enumerate(running) if i not in victims]
        )
        # The scheduler requeues each entry once, even on an empty prefill.
        self.assertCountEqual(adder.preempt_list, [running[i] for i in victims])
        self.assertEqual(
            scheduler.req_to_token_pool.available_size(),
            rows - len(running) - held + len(victims),
        )
        self.assertEqual(adder.rem_total_tokens, kv - 7 * len(batch.reqs))
        self.assertEqual(allowed, admit)
        if allowed:
            candidate.refresh_fill_ids()
            adder.add_one_req(candidate, False, None)
            self.assertIn(candidate, adder.can_run_list)

    def test_joint_preemption_skips_insufficient_victims(self):
        self._check_preemption((0, 30), admit=False)
        self._check_preemption((40, 30), low_first=True, admit=False)

    def test_joint_preemption_plans_all_required_rows(self):
        self._check_preemption((0, 1), victims=(0, 1))
        self._check_preemption((40, 39), low_first=True, victims=(0, 1))
        self._check_preemption((1, 0), rows=257, victims=(1,))
        self._check_preemption((39, 40), rows=257, low_first=True, victims=(1,))

    def test_joint_preemption_requires_beam_kv(self):
        # One free row short. The 359-token charge must fit strictly after
        # reclaiming the victims' decode reservations.
        self._check_preemption((0, 1), rows=257, kv=359, admit=False)
        self._check_preemption((0, 1), rows=257, kv=360, victims=(0, 1))

    def test_priority_preemption_rechecks_reserved_rows(self):
        wide = _request("wide", beam=False)
        wide.beam_group = BeamGroup(
            beam_width=300, max_new_tokens=3, device_history=True
        )
        # A held chunk has already consumed its row. The wide leader promises
        # another 300, leaving the candidate two short.
        chunk = _request("chunk", beam=False)
        chunk.kv.req_pool_idx = 2
        self._check_preemption((0, 1), rows=557, admitted=(wide, chunk), victims=(0, 1))
        self._check_preemption((), rows=556, admitted=(wide,))

    def test_preemption_counts_pp_leaders_and_leaves_ordinary_requests_alone(self):
        self._check_preemption((0, 1), rows=258, pp_limit=1, victims=(0, 1))
        self._check_preemption((0, 1), ordinary=True)


if __name__ == "__main__":
    unittest.main()
