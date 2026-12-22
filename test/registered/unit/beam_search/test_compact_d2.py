"""Fixed-score regressions for trie beams with fewer roots than beam slots."""

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.beam_search import joint_select
from sglang.srt.beam_search.batch_tail import append_beam_tail
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.fork import free_member_rows
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    published_topology,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestCompactCandidates(CustomTestCase):
    def test_tied_cutoff_matches_full_frontier(self):
        # Compare with this device's native tie break, including W > codebook.
        for width, cols, first_valid in ((4, 4, 1), (5, 3, 2)):
            with self.subTest(width=width, cols=cols):
                cum = torch.full((width,), -torch.inf)
                cum[:2] = torch.tensor([-1.0, -2.0])
                values = torch.zeros(width, cols)
                values[0, first_valid:] = -torch.inf
                tokens = torch.arange(cols).expand(width, -1)
                stop = torch.tensor([99])
                native = joint_select(cum, values, tokens, stop, width, width)
                compact = joint_select(
                    cum[:2],
                    values[:2],
                    tokens[:2],
                    stop,
                    width,
                    width,
                    pad_parent_rows_to=width,
                )
                for name in ("parent_idx", "next_tokens", "new_cum_logprobs"):
                    self.assertTrue(
                        torch.equal(getattr(native, name), getattr(compact, name))
                    )

    def test_score_dead_candidates_only_index_real_parents(self):
        # With every score -inf topk can pick a padded row. Both the token
        # gather and the later KV gather must still refer to a real parent.
        tokens = torch.tensor([[6, 7], [8, 9]])
        sel = joint_select(
            torch.full((2,), -torch.inf),
            torch.zeros(2, 2),
            tokens,
            torch.empty(0, dtype=torch.int64),
            4,
            4,
            pad_parent_rows_to=4,
        )
        self.assertTrue(torch.isneginf(sel.new_cum_logprobs).all())
        self.assertTrue(((0 <= sel.parent_idx) & (sel.parent_idx < 2)).all())
        self.assertTrue(
            (tokens[sel.parent_idx] == sel.next_tokens[:, None]).any(1).all()
        )


class _Model:
    hf_config = SimpleNamespace()
    model_path = revision = None
    is_draft_model = is_encoder_decoder = False
    vocab_size = 32


def _trie(roots):
    valid = torch.zeros(4, dtype=torch.bool)
    valid[list(roots)] = True
    edges = valid[:, None].expand(-1, 4).clone()
    if roots == (0, 1):
        # Five legal D2 prefixes. Ties for the last three slots determine
        # whether the high-scoring D3 continuation (1, 3, 0) can win.
        edges[0, 1:] = False
    count = int(edges.sum())
    return BeamTrieConstraint(
        TrieOutputHeadConfig("", 2, 4, 3),
        valid,
        edges,
        edges.flatten()[:, None].expand(-1, 4),
        None,
        (len(roots), count, 4 * count),
    )


class TestCompactRelay(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology(page_size=1))

    def _setup(self, mode, roots, width, n, stop=None):
        self.freed, self.returned, self.relay = [], [], []
        self.rows = torch.tensor([7, 2, 0, 5, 3][:width])
        self.table = torch.arange(8 * 6, dtype=torch.int32).view(8, 6) + 100
        pool = SimpleNamespace(device="cpu", req_to_token=self.table, size=8)
        storage = SimpleNamespace(
            requests=pool,
            take_rows=lambda count: self.rows[1 : count + 1].tolist(),
            release_rows=self.returned.extend,
            free_tokens=lambda ids: self.freed.extend(ids.tolist()),
        )
        with envs.SGLANG_BEAM_FIRST_LEVEL_MODE.override(mode):
            coord = BeamCoordinator(
                model_config=_Model,
                spec_algorithm=SimpleNamespace(is_none=lambda: True),
                dllm_enabled=False,
                max_req_len=128,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=SimpleNamespace(
                    size=128, page_size=1, storage=storage
                ),
                tree_cache=SimpleNamespace(
                    supports_swa=lambda: False, supports_mamba=lambda: False
                ),
                future_map=SimpleNamespace(
                    stash=lambda rows, payload: self.relay.append(
                        (rows, payload.bonus_tokens)
                    )
                ),
                trie_constraint=_trie(roots) if roots else None,
            )
        params = SamplingParams(
            beam_width=width,
            max_new_tokens=3,
            n=n,
            ignore_eos=stop is None,
            stop_token_ids=[stop] if stop is not None else None,
        )
        req = Req("beam", "", array("q", [15, 16, 17, 18]), params)
        recv = SimpleNamespace(
            session_params=None,
            return_logprob=False,
            return_hidden_states=False,
            return_sampling_mask=False,
            return_routed_experts=False,
        )
        error = coord.validate_and_init(req, recv)
        if stop == 2:
            self.assertIn("stop tokens", error)
            return
        self.assertIsNone(error)
        req.kv.req_pool_idx = 7
        req.kv.set_row_len(4)
        return coord, req

    def _run(
        self,
        mode,
        roots=(0, 1),
        width=4,
        *,
        compact_head=False,
        n=1,
        overlap=True,
        stop=None,
        cancel=None,
    ):
        coord, req = self._setup(mode, roots, width, n, stop)
        group = req.beam_group
        narrow = mode == "compact_d2" and roots and len(roots) < width
        active = len(roots) if narrow else width
        allocated = []
        history = []
        for depth, count in enumerate((1, active, width)):
            tick = depth + 1
            lens = torch.tensor([4 + depth])
            b = SimpleNamespace(
                reqs=[req],
                device="cpu",
                forward_iter=tick,
                beam_tail=None,
                spec_algorithm=coord.spec_algorithm,
                forward_mode=ForwardMode.DECODE if depth else ForwardMode.EXTEND,
                req_pool_indices=self.rows[:1],
                req_pool_indices_cpu=self.rows[:1],
                seq_lens=lens,
                seq_lens_cpu=lens,
                orig_seq_lens=lens,
            )
            if depth:
                append_beam_tail(b)
                self.assertEqual(
                    b.req_pool_indices.tolist(), self.rows[:count].tolist()
                )
                start = 40 + len(allocated)
                slots = torch.arange(start, start + count, dtype=torch.int32)
                self.table[b.req_pool_indices, 3 + depth] = slots
                allocated.extend(slots.tolist())
                req.kv.allocate_decode(1)
                if depth == 1 and cancel == "allocated":
                    coord._abort_group(group)
                    break

            x = torch.zeros(count, _Model.vocab_size)
            if depth == 0:
                x[0, 2:4] = torch.tensor([2.0, 1.0])
                if roots == (0, 3):
                    x[0, 5] = 4
            elif depth == 2 and roots:
                x[:, 10] = 1
                x[(group.trie_prefix_codes == torch.tensor([1, 3])).all(1), 10] = 14
            normalizer = None
            if compact_head:
                # Use the same full-vocabulary partition function for both layouts.
                lse = torch.logsumexp(x, dim=1)
                normalizer = torch.stack((x.amax(1), lse - x.amax(1)), dim=1)
                begin = 2 + depth * 4
                x = x[:, begin : begin + 4]
            out = LogitsProcessorOutput(next_token_logits=x, beam_normalizer=normalizer)
            fwd = SimpleNamespace(
                forward_mode=b.forward_mode, positions=torch.arange(count)
            )
            capture_pre_sample_logits(b, fwd, out)
            result = SimpleNamespace(logits_output=out)
            if depth == 0:
                coord.maybe_select_and_relay(b, result, chunked_req=req)
                self.assertFalse(self.relay)
                self.assertIsNone(group.all_rows)
            coord.maybe_select_and_relay(b, result)
            rows, tokens = self.relay[-1]
            expected = active if depth == 0 else width
            self.assertEqual(rows.tolist(), self.rows[:expected].tolist())
            self.assertEqual(tokens.numel(), expected)
            if depth < 2:
                sel = group.last_staged_selection()
                self.assertEqual(sel.next_tokens.numel(), width)
                self.assertTrue(torch.equal(sel.next_tokens[:expected], tokens))
                self.assertEqual(group.frontier_cum_logprobs.numel(), expected)
                history.append(
                    (
                        sel.next_tokens.tolist(),
                        sel.parent_idx.tolist(),
                        sel.new_cum_logprobs.tolist(),
                    )
                )
                if roots:
                    self.assertEqual(group.trie_prefix_codes.shape, (expected, tick))
                if depth == 1:
                    self.assertEqual(
                        group.pending_orphans[0].old_mapping.shape, (active, 1)
                    )
                    self.assertTrue(
                        torch.equal(self.table[rows, 4], slots[sel.parent_idx])
                    )
            self.assertEqual(
                group.extra_uncached_tokens(), len(allocated) - len(self.freed) - depth
            )
            if cancel == "retract" and depth == 1:
                # Retraction releases reachable slots before retire drains
                # the stash of orphans. The two sets must be disjoint.
                free_member_rows(group, coord._storage())
                self.assertTrue(group.pending_orphans)
                coord.retire_group(req)
                break
            if cancel == tick:
                coord._abort_group(group)
                break
            if tick == 1 + overlap:
                coord.commit_prefill(req, 1)
                self.assertFalse(self.freed)
            if tick == 2 + overlap:
                coord.commit_decode([req], 2)
                self.assertEqual(group.slots_freed, len(self.freed))
                self.assertEqual(
                    group.extra_uncached_tokens(),
                    len(allocated) - len(self.freed) - depth,
                )
            if tick == 3:
                coord.commit_decode([req], 3)

        self.assertTrue(group.retired)
        coord.retire_group(req)
        self.assertEqual(coord._num_live_groups, 0)
        self.assertFalse(group.pending_orphans)
        self.assertCountEqual(self.freed, allocated)
        self.assertCountEqual(self.returned, self.rows[1:].tolist())
        self.assertEqual(req.kv.kv_allocated_len, 4)
        self.assertEqual(len(group.final_results), 0 if cancel else width)
        return history, [(r.tokens, r.cum_logprob) for r in group.final_results]

    def test_native_history_and_final_ranking(self):
        for roots, width in (
            ((0, 1), 4),
            ((0, 1), 5),
            ((3,), 3),
            ((0, 3), 3),
            ((1, 3), 2),
            ((0, 2, 3), 2),
        ):
            for compact, stop in ((False, None), (True, 31), (True, None)):
                with self.subTest(roots=roots, width=width, compact=compact, stop=stop):
                    kwargs = dict(
                        roots=roots,
                        width=width,
                        compact_head=compact,
                        overlap=compact,
                        n=1 if stop is not None else width,
                        stop=stop,
                    )
                    self.assertEqual(
                        self._run("native", **kwargs), self._run("compact_d2", **kwargs)
                    )

    def test_abort_reclaims_only_allocated_slots(self):
        self._run("compact_d2", roots=(0, 3), cancel="retract")
        for when in (1, "allocated", 2, 3):
            with self.subTest(when=when):
                self._run("compact_d2", cancel=when)

    def test_mode_and_admission(self):
        for mode in ("fused_prefill", "fused_prefill_pruned", "unknown"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(ValueError, "SGLANG_BEAM_FIRST_LEVEL_MODE"),
            ):
                self._setup(mode, (0, 1), 4, 1)
        self._setup("compact_d2", (0, 1), 4, 1, stop=2)
        self.assertTrue(self._setup(" COMPACT_D2 ", (0, 1), 4, 1)[0].compact_d2)
        self.assertFalse(self._setup("", (0, 1), 4, 1)[0].compact_d2)
        self.assertEqual(
            self._run("native", roots=None), self._run("compact_d2", roots=None)
        )


if __name__ == "__main__":
    unittest.main()
