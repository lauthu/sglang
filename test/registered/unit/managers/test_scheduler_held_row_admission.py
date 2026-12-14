"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537),
a parked chunked request lets no one be admitted ahead of it, and the shortest-prefill-first
load scaling reaches admission."""

import inspect
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.shortest_prefill_load import ShortestPrefillLoadScaling
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    owner_list = None
    pp_linker_verdict_pending = False

    def __init__(
        self,
        holds_row,
        rid=None,
        input_len=0,
        prefix_len=0,
        input_embeds=None,
        bidir_prefix_len=-1,
    ):
        self.rid = rid
        self.origin_input_ids = [0] * input_len
        self.output_ids = []
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.num_matched_prefix_tokens = prefix_len
        self.prefix_len = prefix_len
        self.arrival_processed_tokens = 0
        self.cache_request_handle = None
        self.time_stats = SimpleNamespace(wait_queue_entry_time=0.0)
        self.kv = SimpleNamespace(holds_kv=holds_row)
        self.beam_group = None
        self.token_indices_to_pool = None
        self.input_embeds = input_embeds
        self.bidir_prefix_len = bidir_prefix_len

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)

    def init_next_round_input(self, tree_cache=None, **_):
        pass


class _Adder(PrefillAdder):
    """Admits whatever the gate lets through; the final chunk joins first."""

    def __init__(self, *args, **kwargs):
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_chunk_tokens = 0

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        return None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _ParkingAdder(_Adder):
    """The chunked request finds no budget and stays out of the batch."""

    def add_chunked_req(self, req):
        return req


class _LimitsAdder(_Adder):
    """Records the pass limits it gets; the chunked request may continue."""

    def __init__(self, chunk_continues, *args, **kwargs):
        super().__init__()
        limits = inspect.signature(PrefillAdder).bind(*args, **kwargs).arguments
        self.chunk_continues = chunk_continues
        self.rem_input_tokens = limits["rem_input_tokens"]
        self.rem_chunk_tokens = limits["rem_chunk_tokens"]
        self.chunked_req_limit = None

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        return req if self.chunk_continues else None


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(self, running, final_chunk, waiting, adder_class=_Adder):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([final_chunk], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.policy = Mock(
            _bounded_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.policy.shortest_prefill_chunk_limit.return_value = None
        s.policy.prefill_token_budget.return_value = None
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: adder_class
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = NUM_ROWS
        s.dllm_config = None
        s.enable_lora = False
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.spec_algorithm = None
        # The final chunk and the running requests hold rows; one row is free.
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - len(running) - 1
        )
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def _admitted(self, disaggregation_mode):
        running = [_Req(holds_row=True), _Req(holds_row=True)]
        final_chunk = _Req(holds_row=True)
        waiting = _Req(holds_row=False)
        running_batch = ScheduleBatch(reqs=running)
        s = self._scheduler(running, final_chunk, [waiting])

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(
                pp_max_micro_batch_size=NUM_ROWS,
                disaggregation_mode=disaggregation_mode.value,
            ),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
        return (
            built.exception.args[0],
            running_batch.batch_is_full,
            final_chunk,
            waiting,
        )

    def test_final_chunk_leaves_the_free_row_to_a_waiting_request(self):
        for mode in (DisaggregationMode.NULL, DisaggregationMode.PREFILL):
            with self.subTest(mode=mode):
                can_run_list, batch_is_full, final_chunk, waiting = self._admitted(mode)
                self.assertEqual(can_run_list, [final_chunk, waiting])
                self.assertFalse(batch_is_full)

    def test_parked_chunk_admits_no_waiting_request(self):
        running = [_Req(holds_row=True)]
        parked = _Req(holds_row=True)
        waiting = _Req(holds_row=False)
        running_batch = ScheduleBatch(reqs=running)
        s = self._scheduler(running, parked, [waiting], _ParkingAdder)
        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=_BatchBuilt),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            new_batch, _ = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertIsNone(new_batch)
        self.assertIs(s.chunked_req, parked)
        self.assertEqual(list(s.waiting_queue), [waiting])

    def test_bidir_and_input_embeds_requests_stay_in_separate_prefill_batches(self):
        for first_embeds in (True, False):
            with self.subTest(first_embeds=first_embeds):
                first = _Req(
                    holds_row=False,
                    rid="first",
                    input_len=0 if first_embeds else 4,
                    input_embeds=[[0.1, 0.2]] if first_embeds else None,
                    bidir_prefix_len=-1 if first_embeds else 2,
                )
                second = _Req(
                    holds_row=False,
                    rid="second",
                    input_len=4 if first_embeds else 0,
                    input_embeds=None if first_embeds else [[0.3, 0.4]],
                    bidir_prefix_len=2 if first_embeds else -1,
                )
                third = _Req(
                    holds_row=False,
                    rid="third",
                    input_len=0 if first_embeds else 4,
                    input_embeds=[[0.5, 0.6]] if first_embeds else None,
                    bidir_prefix_len=-1 if first_embeds else 2,
                )
                s = self._scheduler(
                    running=[],
                    final_chunk=first,
                    waiting=[second, third],
                )
                move(items=[first], dst=s.waiting_queue, at=0)

                def capture(can_run_list, *_args, **_kwargs):
                    raise _BatchBuilt([r.rid for r in can_run_list])

                with (
                    get_context().override_server_args(
                        pp_max_micro_batch_size=NUM_ROWS
                    ),
                    patch.object(ScheduleBatch, "init_new", side_effect=capture),
                    patch("sglang.srt.managers.scheduler.set_time_batch"),
                ):
                    with self.assertRaises(_BatchBuilt) as built:
                        s._get_new_batch_prefill_raw(
                            prefill_delayer_single_pass=None,
                            running_batch=ScheduleBatch(reqs=[]),
                        )
                self.assertEqual(built.exception.args[0], ["first", "third"])

    def _build_batch(self, s, running_batch, chunk_continues):
        adders = []

        def make_adder(*args, **kwargs):
            adders.append(_LimitsAdder(chunk_continues, *args, **kwargs))
            return adders[-1]

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        s.get_prefill_adder_class = lambda: make_adder
        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
        return built.exception.args[0], adders[0]

    def _admit_beside_chunk(self, chunk_continues):
        # 4096 tokens left in the chunk and 4096 waiting: the class boundary
        # halves twice to 2048, and the budget doubles once to 2048.
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_load_scaling=ShortestPrefillLoadScaling.resolve(
                chunked_prefill_size=8192,
                halving_chunks=0.5,
                decay_start_chunks=0,
                budget_min_ratio=0.125,
                budget_doubling_chunks=1,
            ),
        )
        chunk = _Req(holds_row=True, rid="chunk", input_len=6096, prefix_len=2000)
        small = _Req(holds_row=False, rid="small", input_len=500)
        mid = _Req(holds_row=False, rid="mid", input_len=3596)
        s = self._scheduler([], chunk, [mid, small])
        s.policy = policy
        with patch.object(policy, "_compute_prefix_matches", return_value=set()):
            can_run_list, adder = self._build_batch(
                s, ScheduleBatch(reqs=[]), chunk_continues
            )
        return [req.rid for req in can_run_list], adder

    def test_arrival_ordered_request_waits_only_beside_a_continuing_chunk(self):
        for chunk_continues, admitted in (
            (True, ["chunk", "small"]),
            (False, ["chunk", "small", "mid"]),
        ):
            with self.subTest(chunk_continues=chunk_continues):
                self.assertEqual(self._admit_beside_chunk(chunk_continues)[0], admitted)

    def test_mixed_decode_rows_do_not_come_out_of_the_budget(self):
        """With mixed chunk the adder takes the decode rows out of its limits, so a
        token budget must reach it with those rows added back."""
        running = [_Req(holds_row=True), _Req(holds_row=True)]
        s = self._scheduler(running, _Req(holds_row=True), [_Req(False)])
        s.is_mixed_chunk = True
        s.policy.prefill_token_budget.return_value = 1024
        _, adder = self._build_batch(s, ScheduleBatch(reqs=running), False)
        self.assertEqual(adder.rem_input_tokens, 1024 + len(running))
        self.assertEqual(adder.rem_chunk_tokens, 1024 + len(running))

    def _fused_prefill_pass(self, mode, mixed, budget, input_limit, chunk_limit, count):
        def request(rid, length):
            return Req(
                rid,
                "",
                array("q", range(length)),
                SamplingParams(max_new_tokens=3, ignore_eos=True),
            )

        def capture(*args, **kwargs):
            raise _BatchBuilt(PrefillAdder(*args, **kwargs))

        running = [request(f"running-{i}", 1) for i in range(mixed)]
        # Two requests share the 100-token extend. The first resumes a cached chunk.
        prefix = 24 if count == 2 else 0
        reqs = [
            request(str(i), 100 // count + (prefix if i == 0 else 0))
            for i in range(count)
        ]
        s = self._scheduler(running, reqs[0], reqs[1:], capture)
        if not prefix:
            move([reqs[0]], s.waiting_queue)
        s.max_running_requests = 128
        s.req_to_token_pool = ReqToTokenPool(128, 128, "cpu", False)
        allocator = TokenToKVPoolAllocator(4096, torch.float16, "cpu", None, False)
        s.token_to_kv_pool_allocator = allocator
        s.tree_cache = RadixCache.create_simulated(mock_allocator=allocator)
        s.max_prefill_tokens = input_limit
        s.chunked_prefill_size = chunk_limit
        s.is_mixed_chunk = True
        s.policy.prefill_token_budget.return_value = budget
        with self.assertRaises(_BatchBuilt) as built:
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None,
                running_batch=ScheduleBatch(reqs=running),
            )
        adder = built.exception.args[0]

        for i, req in enumerate(reqs):
            req.beam_group = BeamGroup(
                beam_width=2, max_new_tokens=3, device_history=True
            )
            if mode == "fused_prefill":
                req.beam_group.reserved_width = 32
            req.init_next_round_input(s.tree_cache)
            if i == 0 and prefix:
                req.prefix_len = prefix
                self.assertIsNone(adder.add_chunked_req(req))
            else:
                self.assertEqual(
                    adder.add_one_req(req, False, None), AddReqResult.CONTINUE
                )
        self.assertEqual(adder.can_run_list, reqs)
        adder.snapshot_fused_prefill_kv_budget()
        lens = torch.tensor([req.extend_end for req in reqs])
        batch = ScheduleBatch(
            reqs=reqs,
            forward_mode=ForwardMode.EXTEND,
            device="cpu",
            tree_cache=s.tree_cache,
            req_to_token_pool=s.req_to_token_pool,
            req_pool_indices=torch.arange(count),
            seq_lens=lens,
            seq_lens_cpu=lens,
            orig_seq_lens=lens,
            prefix_lens=[r.prefix_len for r in reqs],
            extend_lens=[r.extend_len for r in reqs],
            extend_num_tokens=100,
            input_ids=torch.arange(100),
            out_cache_loc=allocator.alloc(100),
        )

        class Model:
            hf_config = SimpleNamespace()
            model_path = revision = None
            is_draft_model = False
            vocab_size = 128

        coordinator = BeamCoordinator(
            model_config=Model,
            spec_algorithm=None,
            dllm_enabled=False,
            max_req_len=128,
            req_to_token_pool=s.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            tree_cache=s.tree_cache,
            future_map=None,
            _num_live_groups=count,
            mode=mode,
            fusion_enabled=True,
            order="sorted",
            trie_constraint=BeamTrieConstraint(
                TrieOutputHeadConfig("", 0, 32, 3),
                torch.ones(32, dtype=torch.bool),
                torch.ones((32, 32), dtype=torch.bool),
                torch.ones((1024, 32), dtype=torch.bool),
                None,
                (32, 1024, 32768),
            ),
        )

        def balances():
            return (
                adder.rem_input_tokens,
                adder.rem_chunk_tokens,
                adder.num_mixed_decode_tokens,
                adder.rem_total_tokens,
                allocator.available_size(),
            )

        before = balances()
        self.assertEqual(
            before[:3],
            (
                min(input_limit - mixed, budget or input_limit) - 100,
                min(chunk_limit - mixed, budget or chunk_limit) - 100,
                mixed,
            ),
        )
        coordinator.maybe_prepare_fused_prefill(batch, adder)
        rows = 100 + count * 32
        fits = rows <= min(input_limit, chunk_limit, budget or input_limit)
        expected = rows if fits else 100
        self.assertEqual(batch.extend_num_tokens, expected)
        self.assertEqual(len(batch.input_ids), expected)
        self.assertEqual(len(batch.out_cache_loc), expected)
        if fits:
            self.assertEqual(
                balances()[:3],
                (
                    min(input_limit, budget or input_limit) - rows,
                    min(chunk_limit, budget or chunk_limit) - rows,
                    0,
                ),
            )
        else:
            self.assertEqual(balances(), before)

    def test_fused_prefill_respects_scaled_prefill_only_budget(self):
        scaling = ShortestPrefillLoadScaling.resolve(
            chunked_prefill_size=1024,
            halving_chunks=4,
            decay_start_chunks=None,
            budget_min_ratio=None,
            budget_doubling_chunks=None,
        )
        budget = scaling.token_budget(100, page_size=1, align=None)
        self.assertEqual(budget, 130)
        with published_topology(pp_max_micro_batch_size=128):
            for mode in ("fused_prefill", "fused_prefill_pruned"):
                for case in (
                    # Mixed decode rows, policy budget, input limit, chunk limit, leaders.
                    *((m, budget, 16384, 1024, 1) for m in (0, 1, 2, 8)),
                    (8, 131, 16384, 1024, 1),
                    (8, 132, 16384, 1024, 1),
                    (8, None, 132, 132, 1),
                    (8, 132, 131, 1024, 1),
                    (8, 132, 16384, 131, 1),
                    (8, 135, 132, 1024, 1),
                    (8, 135, 16384, 132, 1),
                    (8, 163, 16384, 1024, 2),
                    (8, 164, 16384, 1024, 2),
                ):
                    with self.subTest(mode=mode, case=case):
                        self._fused_prefill_pass(mode, *case)


if __name__ == "__main__":
    unittest.main()
