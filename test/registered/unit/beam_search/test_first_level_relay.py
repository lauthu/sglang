"""Fixed-logit first-level regressions through worker capture and scheduler relay."""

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

from sglang.srt.beam_search.batch_tail import append_beam_tail
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.beam_search.trie_output_head import beam_trie_logits
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Model:
    hf_config = SimpleNamespace()
    model_path = revision = None
    is_draft_model = False
    is_encoder_decoder = False


def _budget(rows, mixed=0, capacity=8192):
    tree = MagicMock(disable=True)
    tree.supports_mamba.return_value = tree.supports_swa.return_value = False
    tree.evictable_size.return_value = tree.window_checkpoint_interval.return_value = 0
    allocator = MagicMock(
        size=capacity, page_size=1, pools_share_memory=False, has_window_pool=False
    )
    allocator.available_size.return_value = capacity
    allocator.request_slot_reserve.return_value = 0
    allocator.create_prefill_budget.side_effect = lambda cache, **kw: PrefillBudget(
        allocator, cache, **kw
    )
    return PrefillAdder(1, tree, allocator, None, 1.0, rows, rows, mixed)


class TestFirstLevelRelay(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology(page_size=1))

    def _run(
        self,
        mode,
        roots,
        width,
        *,
        order="sorted",
        companion=None,
        abort=False,
        prompt_len=4,
        capacity=8192,
        available=None,
        expect_fused=None,
    ):
        # R=2 reproduces the D2 tied cutoff, R=3 the joint-search counterexample.
        size = max(4, roots)
        valid = torch.arange(size) < roots
        edges = valid[:, None].expand(-1, size).clone()
        if roots == 2:
            edges[0, 1:] = False
        trie = BeamTrieConstraint(
            TrieOutputHeadConfig("", 2, size, 3),
            valid,
            edges,
            edges.flatten()[:, None].expand(-1, size),
            None,
            (roots, int(edges.sum()), size * int(edges.sum())),
        )
        starts = [trie.config.token_start_for_depth(i) for i in range(3)]
        model = _Model()
        model.vocab_size = max(32, trie.config.token_end)
        req = Req(
            "leader",
            "",
            array("q", (10 + i % 4 for i in range(prompt_len))),
            SamplingParams(beam_width=width, max_new_tokens=3, n=1, ignore_eos=True),
        )
        table = torch.full((64, prompt_len + 2), -999, dtype=torch.int32)
        table[0, :prompt_len] = torch.arange(prompt_len)
        pool = SimpleNamespace(device="cpu", req_to_token=table, size=len(table))
        adder = _budget(
            prompt_len + roots - int(companion == "short"),
            mixed=int(companion == "running"),
            capacity=capacity,
        )
        allocator = adder.token_to_kv_pool_allocator
        if available is not None:
            allocator.available_size.return_value = available
        allocated, freed, taken, returned = [], [], [], []

        def allocate(tree, count):
            self.assertLessEqual(count, allocator.available_size())
            start = prompt_len + len(allocated)
            slots = torch.arange(start, start + count)
            allocated.extend(slots.tolist())
            return slots

        def take(count):
            taken.extend(range(1, count + 1))
            return taken.copy()

        allocator.storage = SimpleNamespace(
            requests=pool,
            take_rows=take,
            release_rows=returned.extend,
            free_tokens=lambda ids: freed.extend(ids.tolist()),
        )
        coordinator = BeamCoordinator(
            model_config=model,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            dllm_enabled=False,
            max_req_len=4096,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            tree_cache=adder.tree_cache,
            future_map=SimpleNamespace(stash=lambda rows, payload: None),
            trie_constraint=trie,
            mode=mode,
            order=order,
            fusion_enabled=mode.startswith("fused_prefill"),
        )

        recv = SimpleNamespace(
            session_params=None,
            return_logprob=False,
            return_hidden_states=False,
            return_sampling_mask=False,
            return_routed_experts=False,
        )
        self.assertIsNone(coordinator.validate_and_init(req, recv))
        group = req.beam_group
        req.refresh_fill_ids()
        self.assertEqual(adder.add_one_req(req, False, None), AddReqResult.CONTINUE)
        self.assertEqual(adder.can_run_list, [req])
        self.assertTrue(req.extend_is_final)
        free_after_prompt = allocator.available_size() - prompt_len
        if mode == "fused_prefill_pruned":
            self.assertEqual(
                adder.rem_total_tokens,
                free_after_prompt - 1 - 2 * width - adder.num_mixed_decode_tokens,
            )
        if coordinator.fusion_enabled:
            adder.snapshot_fused_prefill_kv_budget()
        # Model the live pool debit in prepare_for_extend after the snapshot.
        allocator.available_size.side_effect = lambda: (
            free_after_prompt - len(allocated) + len(freed)
        )
        req.kv.req_pool_idx = 0
        req.kv.set_row_len(prompt_len)

        def batch(tick, forward):
            length = req.kv.kv_allocated_len
            return SimpleNamespace(
                reqs=[req],
                forward_mode=forward,
                forward_iter=tick,
                device="cpu",
                spec_algorithm=SimpleNamespace(is_none=lambda: True),
                beam_tail=None,
                qrp_fused_prefill_plan=None,
                req_to_token_pool=pool,
                req_pool_indices=torch.tensor([0]),
                req_pool_indices_cpu=torch.tensor([0]),
                seq_lens=torch.tensor([length]),
                seq_lens_cpu=torch.tensor([length]),
                orig_seq_lens=torch.tensor([length]),
                input_ids=torch.tensor(req.origin_input_ids),
                prefill_input_ids_cpu=None,
                input_embeds=None,
                return_logprob=False,
                prefix_lens=[0],
                extend_lens=[prompt_len],
                extend_num_tokens=prompt_len,
                out_cache_loc=torch.arange(prompt_len),
                tree_cache=adder.tree_cache,
            )

        def submit(b, logits, selected=None, chunk=None):
            out = LogitsProcessorOutput(
                next_token_logits=logits, beam_selected_branch_indices=selected
            )
            fwd = SimpleNamespace(
                forward_mode=b.forward_mode, positions=torch.arange(len(logits))
            )
            capture_pre_sample_logits(b, fwd, out)
            coordinator.maybe_select_and_relay(
                b, SimpleNamespace(logits_output=out), chunked_req=chunk
            )

        def second(codes):
            x = torch.zeros(len(codes), model.vocab_size)
            if roots >= 3:
                x[codes != 2, starts[1] : starts[1] + 2] = torch.tensor([0.5, 0.1])
                x[codes == 2, starts[1]] = 10
            return x

        b = batch(1, ForwardMode.EXTEND)
        chunk = None
        if companion in ("ordinary", "chunk"):
            other = SimpleNamespace(beam_group=None, extend_is_final=False)
            if companion == "chunk":
                other.beam_group = BeamGroup(beam_width=2, max_new_tokens=3)
                chunk = other
            b.reqs.append(other)
        with patch(
            "sglang.srt.mem_cache.allocation.alloc_token_slots", side_effect=allocate
        ):
            coordinator.maybe_prepare_fused_prefill(b, adder)
        plan = b.qrp_fused_prefill_plan
        if expect_fused is None:
            expect_fused = coordinator.fusion_enabled and companion in (None, "running")
        self.assertEqual(plan is not None, expect_fused)
        d1 = torch.zeros(len(b.reqs), model.vocab_size)
        d1[0, 2 : 2 + roots] = torch.arange(roots, 0, -1).float()
        if plan is not None:
            self.assertEqual(adder.rem_chunk_tokens, 0)
            self.assertEqual(len(allocated), roots)
            self.assertEqual(b.extend_num_tokens, prompt_len + roots)
            if mode == "fused_prefill_pruned":
                self.assertEqual(plan.projected_output_rows, 1 + min(roots, width))
            if abort == "before_relay":
                coordinator.retire_group(req)
                coordinator.retire_group(req)
                self.assertCountEqual(freed, allocated)
                self.assertEqual(allocator.available_size(), free_after_prompt)
                self.assertIsNone(group.unbound_prefill_slots)
                self.assertFalse(taken)
                return
            self.assertEqual(b.extend_lens, [prompt_len])
            if companion == "running":
                running = SimpleNamespace(
                    reqs=[SimpleNamespace(beam_group=None)],
                    input_ids=torch.tensor([77]),
                    return_logprob=False,
                    is_empty=lambda: False,
                )
                _, deferred = Scheduler._maybe_mix_with_running(
                    SimpleNamespace(is_mixed_chunk=True), b, running
                )
                self.assertIs(deferred, running)
                self.assertEqual(deferred.input_ids.tolist(), [77])
                self.assertEqual(
                    b.input_ids[plan.logits_select_indices].tolist(),
                    [13, *[2 + c for c in plan.root_codes.tolist()]],
                )
            codes = plan.root_codes
            # A per-call compact-head decline must also gather the right dense rows.
            output = beam_trie_logits(
                SimpleNamespace(
                    beam_trie_output_head=None,
                    _get_logits=lambda states, *a, **kw: states,
                ),
                torch.cat([d1, second(codes)]),
                None,
                SimpleNamespace(beam_trie_levels=None, beam_fused_prefill_plan=plan),
            )
            slot_codes = dict(zip(allocated, codes.tolist(), strict=True))
            submit(b, output.logits, output.selected_branch_indices)
        else:
            self.assertFalse(allocated)
            self.assertEqual(b.extend_num_tokens, prompt_len)
            submit(b, d1, chunk=chunk)
            codes = group.trie_prefix_codes[:, 0]
            if mode == "fused_prefill" or (mode == "compact_d2" and roots < width):
                self.assertEqual(len(group.current_all_rows), roots)
            b = batch(2, ForwardMode.DECODE)
            append_beam_tail(b)
            if mode == "fused_prefill_pruned":
                self.assertEqual(len(b.req_pool_indices), min(roots, width))
            slots = allocate(None, len(codes))
            slot_codes = dict(zip(slots.tolist(), codes.tolist(), strict=True))
            table[group.current_all_rows, prompt_len] = slots.int()
            req.kv.allocate_decode(1)
            submit(b, second(codes))
            coordinator.commit_prefill(req, 1)
        prefixes = group.trie_prefix_codes
        self.assertEqual(len(group.current_all_rows), width)
        self.assertEqual(
            [slot_codes[int(x)] for x in table[:width, prompt_len]],
            prefixes[:, 0].tolist(),
        )
        last = batch(b.forward_iter + 1, ForwardMode.DECODE)
        append_beam_tail(last)
        table[:width, prompt_len + 1] = allocate(None, width).int()
        req.kv.allocate_decode(1)
        d3 = torch.zeros(width, model.vocab_size)
        d3[:, starts[2]] = 1
        if roots == 2:
            d3[(prefixes == torch.tensor([1, 3])).all(1), starts[2]] = 14
        submit(last, d3)
        if abort:
            req.to_finish = "cancelled"
        if plan is not None:
            coordinator.commit_prefill(req, 1)
        else:
            coordinator.commit_decode([req], 2)
        coordinator.commit_decode([req], last.forward_iter)
        self.assertTrue(group.retired)
        self.assertCountEqual(freed, allocated)
        self.assertCountEqual(returned, taken)
        self.assertEqual(req.kv.kv_allocated_len, prompt_len)
        self.assertEqual(allocator.available_size(), free_after_prompt)
        triples = [
            (tuple(t - start for t, start in zip(r.tokens, starts)), r.cum_logprob)
            for r in group.final_results
        ]
        self.assertEqual(len({t for t, _ in triples}), 0 if abort else width)
        return prefixes.tolist(), triples

    def test_c2_optional_kv_falls_back_before_rejection(self):
        # P + 2W + one page = 3853. The extra 254 siblings are optional.
        mode = "fused_prefill_pruned"
        case = dict(roots=256, width=2, prompt_len=3848)
        fallback = self._run(mode, **case, capacity=4096, expect_fused=False)
        native = self._run("native", **case, capacity=4096)
        self.assertEqual(fallback, native)
        # A larger pool can also be temporarily short. With 4108 free slots
        # the exact same request can fuse, leaving one spare slot.
        for available, fused in ((4096, False), (4108, True)):
            with self.subTest(available=available):
                self.assertEqual(
                    self._run(mode, **case, available=available, expect_fused=fused),
                    native,
                )
        for abort in ("before_relay", True):
            self._run(mode, **case, available=4108, expect_fused=True, abort=abort)

    def test_joint_search_is_batch_invariant(self):
        # The third best D1 root wins D2 and D3, so a fallback that prunes
        # to two roots cannot satisfy this comparison.
        expected = self._run("fused_prefill", 3, 2)
        self.assertEqual(expected[0], [[2, 0], [0, 0]])
        self.assertEqual(expected[1][0][0], (2, 0, 0))
        self.assertAlmostEqual(expected[1][0][1], -5.600248, places=5)
        for companion in ("ordinary", "chunk", "short"):
            with self.subTest(companion=companion):
                self.assertEqual(
                    self._run("fused_prefill", 3, 2, companion=companion), expected
                )
        self.assertEqual(
            self._run("fused_prefill_pruned", 3, 2), self._run("native", 3, 2)
        )

    def test_fused_mixed_chunk_row_ownership(self):
        for mode in ("fused_prefill", "fused_prefill_pruned"):
            self._run(mode, 3, 2, companion="running", abort="before_relay")
            self._run(mode, 3, 2, companion="running", abort=True)
            self.assertEqual(
                self._run(mode, 3, 2, companion="running"), self._run(mode, 3, 2)
            )

    def test_fused_final_chunk_budget(self):
        for attr in ("rem_input_tokens", "rem_chunk_tokens"):
            adder = _budget(6)
            setattr(adder, attr, 5)
            self.assertFalse(adder.try_reserve_fused_prefill(2 * 3))
            self.assertEqual(getattr(adder, attr), 5)
            setattr(adder, attr, 6)
            self.assertTrue(adder.try_reserve_fused_prefill(2 * 3))
            self.assertEqual((adder.rem_input_tokens, adder.rem_chunk_tokens), (0, 0))

    def test_d2_cutoff_changes_final_winner(self):
        # The D2 tie decides whether (1, 3) can reach its unique high-scoring child.
        for r, w in ((2, 4), (1, 3), (3, 3)):
            native = self._run("native", r, w)
            for mode in ("compact_d2", "fused_prefill", "fused_prefill_pruned"):
                for order in ("sorted", "reverse", "perm:7"):
                    with self.subTest(roots=r, width=w, mode=mode, order=order):
                        self.assertEqual(self._run(mode, r, w, order=order), native)
            self._run("fused_prefill", r, w, abort=True)
        self._run("fused_prefill", 3, 2, companion="short", abort=True)


if __name__ == "__main__":
    unittest.main()
