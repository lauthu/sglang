"""Fixed-logit first-level regressions through worker capture and scheduler relay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.beam_search.batch_tail import append_beam_tail
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.beam_search.trie_output_head import beam_trie_logits
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_mode import ForwardMode

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Model:
    hf_config = SimpleNamespace()
    model_path = revision = None
    is_draft_model = False
    vocab_size = 32


class _Leader(SimpleNamespace):
    """Weak-referenceable request."""


def _budget(rows, mixed=0):
    adder = PrefillAdder.__new__(PrefillAdder)
    adder.num_mixed_decode_tokens = mixed
    adder.rem_input_tokens = adder.rem_chunk_tokens = rows - mixed
    return adder


class TestFirstLevelRelay(CustomTestCase):
    def _run(self, mode, roots, width, *, order="sorted", companion=None, abort=False):
        # R=2 reproduces the D2 tied cutoff, R=3 the joint-search counterexample.
        valid = torch.arange(4) < roots
        edges = valid[:, None].expand(-1, 4).clone()
        if roots == 2:
            edges[0, 1:] = False
        trie = BeamTrieConstraint(
            TrieOutputHeadConfig("", 2, 4, 3),
            valid,
            edges,
            edges.flatten()[:, None].expand(-1, 4).clone(),
            None,
            (roots, int(edges.sum()), 4 * int(edges.sum())),
        )
        group = BeamGroup(beam_width=width, max_new_tokens=3, device_history=True)
        group.trie_prefix_codes = torch.empty(1, 0, dtype=torch.long)
        group.prompt_len = 4
        req = _Leader(
            beam_group=group,
            rid="leader",
            output_ids=[],
            to_finish=None,
            is_retracted=False,
            finished=lambda: False,
            extend_is_final=True,
            kv=ReqKvInfo(req_pool_idx=0, kv_allocated_len=4, kv_committed_len=4),
            finish_outside_step=lambda reason: None,
            clear_requested_finish=lambda: None,
        )
        group.leader = req
        table = torch.full((max(roots, width), 8), -999, dtype=torch.int32)
        table[0, :4] = torch.arange(4)
        pool = SimpleNamespace(device="cpu", req_to_token=table)
        allocated, freed, taken, returned = [], [], [], []

        def allocate(tree, count):
            slots = torch.arange(100 + len(allocated), 100 + len(allocated) + count)
            allocated.extend(slots.tolist())
            return slots

        def take(count):
            taken.extend(range(1, count + 1))
            return taken.copy()

        storage = SimpleNamespace(
            requests=pool,
            take_rows=take,
            release_rows=returned.extend,
            free_tokens=lambda ids: freed.extend(ids.tolist()),
        )
        coordinator = BeamCoordinator(
            model_config=_Model,
            spec_algorithm=None,
            dllm_enabled=False,
            max_req_len=64,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=SimpleNamespace(storage=storage),
            tree_cache=None,
            future_map=SimpleNamespace(stash=lambda rows, payload: None),
            _num_live_groups=1,
            trie_constraint=trie,
            mode=mode,
            order=order,
            fusion_enabled=mode.startswith("fused_prefill"),
        )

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
                input_ids=torch.arange(10, 14),
                prefill_input_ids_cpu=None,
                input_embeds=None,
                return_logprob=False,
                prefix_lens=[0],
                extend_lens=[4],
                extend_num_tokens=4,
                out_cache_loc=torch.arange(4),
                tree_cache=None,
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
            x = torch.zeros(len(codes), 32)
            if roots == 3:
                x[codes != 2, 6:8] = torch.tensor([0.5, 0.1])
                x[codes == 2, 6] = 10
            return x

        b = batch(1, ForwardMode.EXTEND)
        chunk = None
        if companion in ("ordinary", "chunk"):
            other = SimpleNamespace(beam_group=None, extend_is_final=False)
            if companion == "chunk":
                other.beam_group = BeamGroup(beam_width=2, max_new_tokens=3)
                chunk = other
            b.reqs.append(other)
        adder = _budget(
            roots - int(companion == "short"), mixed=int(companion == "running")
        )
        with patch(
            "sglang.srt.mem_cache.allocation.alloc_token_slots", side_effect=allocate
        ):
            coordinator.maybe_prepare_fused_prefill(b, adder)
        plan = b.qrp_fused_prefill_plan
        self.assertEqual(
            plan is not None,
            coordinator.fusion_enabled and companion in (None, "running"),
        )
        d1 = torch.zeros(len(b.reqs), 32)
        d1[0, 2 : 2 + roots] = torch.arange(roots, 0, -1).float()
        if plan is not None:
            self.assertEqual(adder.rem_chunk_tokens, 0)
            if abort == "before_relay":
                coordinator.retire_group(req)
                coordinator.retire_group(req)
                self.assertCountEqual(freed, allocated)
                self.assertIsNone(group.unbound_prefill_slots)
                self.assertFalse(taken)
                return
            self.assertEqual(b.extend_lens, [4])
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
            submit(b, d1, chunk=chunk)
            codes = group.trie_prefix_codes[:, 0]
            if mode == "fused_prefill" or (mode == "compact_d2" and roots < width):
                self.assertEqual(len(group.current_all_rows), roots)
            b = batch(2, ForwardMode.DECODE)
            append_beam_tail(b)
            slots = allocate(None, len(codes))
            slot_codes = dict(zip(slots.tolist(), codes.tolist(), strict=True))
            table[group.current_all_rows, 4] = slots.int()
            req.kv.allocate_decode(1)
            submit(b, second(codes))
            coordinator.commit_prefill(req, 1)
        prefixes = group.trie_prefix_codes
        self.assertEqual(len(group.current_all_rows), width)
        self.assertEqual(
            [slot_codes[int(x)] for x in table[:width, 4]], prefixes[:, 0].tolist()
        )
        last = batch(b.forward_iter + 1, ForwardMode.DECODE)
        append_beam_tail(last)
        table[:width, 5] = allocate(None, width).int()
        req.kv.allocate_decode(1)
        d3 = torch.zeros(width, 32)
        d3[:, 10] = 1
        if roots == 2:
            d3[(prefixes == torch.tensor([1, 3])).all(1), 10] = 14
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
        self.assertEqual(req.kv.kv_allocated_len, 4)
        triples = [
            (tuple(t - start for t, start in zip(r.tokens, (2, 6, 10))), r.cum_logprob)
            for r in group.final_results
        ]
        self.assertEqual(len({t for t, _ in triples}), 0 if abort else width)
        return prefixes.tolist(), triples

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
