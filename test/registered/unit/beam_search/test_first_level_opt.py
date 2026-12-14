# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for first-level physical-row compression (compact_d2) and
fused-prefill sibling branching (fused_prefill)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
    MultiWidthSharedContextInput,
)
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.first_level_opt import (
    FusedPrefillPlan,
    FusedPrefillRequestEntry,
    ordered_valid_root_codes,
    preprune_fused_hidden_states_before_lm_head,
    root_logprobs_for_codes,
)
from sglang.srt.beam_search.fork import collect_orphan_slots, remap_kv_mapping
from sglang.srt.beam_search.joint_select import (
    SelectResult,
    joint_select,
    select_final_topk,
)
from sglang.srt.beam_search.trie_config import load_trie_output_head_config
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _build_small_trie(tmpdir: Path) -> BeamTrieConstraint:
    path = tmpdir / "trie_output_head.safetensors"
    tensors = {
        "root_token_ids": torch.tensor([1, 3, 5], dtype=torch.int32),
        "level1_offsets": torch.tensor([0, 3, 6, 8], dtype=torch.int32),
        "level1_token_ids": torch.tensor([0, 2, 4, 1, 2, 3, 0, 5], dtype=torch.int32),
        "level2_offsets": torch.tensor(
            [0, 2, 4, 6, 8, 10, 12, 14, 16], dtype=torch.int32
        ),
        "level2_token_ids": torch.tensor(
            [0, 1, 2, 3, 4, 5, 0, 2, 1, 3, 4, 6, 1, 5, 2, 7], dtype=torch.int32
        ),
    }
    metadata = {
        "format_version": "1",
        "token_start": "100",
        "codebook_size": "8",
        "num_codebooks": "3",
    }
    save_file(tensors, str(path), metadata=metadata)
    cfg = load_trie_output_head_config(str(path))
    return BeamTrieConstraint.load(cfg, "cpu")


class TestFirstLevelCompressionAndFork(CustomTestCase):
    def test_remap_kv_mapping_expands_compact_sources_to_full_beam(self):
        # 6 physical rows: active D2 ran on rows [0, 1, 2] (width=3), while
        # inactive tail rows [3, 4, 5] contain sentinel garbage (-999) at [4:5].
        req_to_token = torch.full((6, 8), -999, dtype=torch.int64)
        for r in range(6):
            req_to_token[r, :4] = torch.tensor([10, 11, 12, 13])
        req_to_token[0, 4] = 200  # root a_0
        req_to_token[1, 4] = 201  # root a_1 (dies!)
        req_to_token[2, 4] = 202  # root a_2

        all_rows = torch.arange(6, dtype=torch.int64)
        src_rows = torch.arange(3, dtype=torch.int64)
        # 6 survivors all come from parents in {0, 2}; parent 1 is orphaned.
        parent_idx = torch.tensor([0, 2, 0, 2, 2, 0], dtype=torch.int64)

        old_map, new_map = remap_kv_mapping(
            req_to_token,
            rows=all_rows,
            parent_idx=parent_idx,
            prefix_len=4,
            seq_len=5,
            src_rows=src_rows,
        )
        orphans = collect_orphan_slots(old_map, new_map)

        self.assertEqual(orphans.tolist(), [201])
        self.assertEqual(req_to_token[:, 4].tolist(), [200, 202, 200, 202, 202, 200])

    def test_beam_group_active_width_and_extra_uncached_accounting(self):
        class _DummyLeader:
            def __init__(self, kv):
                self.kv = kv

        group = BeamGroup(
            beam_width=6, max_new_tokens=3, device="cpu", device_history=True
        )
        group.prompt_len = 10
        leader = _DummyLeader(kv=ReqKvInfo(kv_allocated_len=11, kv_committed_len=11))
        group.leader = leader
        group.member_rows = torch.arange(1, 6, dtype=torch.int64)
        group.member_rows_cpu = group.member_rows.clone()
        group.all_rows = torch.arange(0, 6, dtype=torch.int64)

        group.set_active_width(3)
        self.assertEqual(group.num_member_rows, 2)
        self.assertEqual(group.current_all_rows.tolist(), [0, 1, 2])

        # D2 allocated 3 slots total (1 on leader + 2 on active members), 1 orphan freed
        group.slots_allocated = 3
        group.slots_freed = 1
        # Leader's generic sum already accounts for (11 - 10) = 1 slot -> extra is (3 - 1) - 1 = 1
        self.assertEqual(group.extra_uncached_tokens(), 1)

        group.set_active_width(6)
        self.assertEqual(group.num_member_rows, 5)
        self.assertEqual(group.current_all_rows.tolist(), [0, 1, 2, 3, 4, 5])

    def test_small_trie_exhaustive_parity_and_tie_boundaries(self):
        with tempfile.TemporaryDirectory() as td:
            constraint = _build_small_trie(Path(td))
            self.assertEqual(constraint.level_cardinalities, (3, 8, 16))

            torch.manual_seed(7)
            vocab_size = 160
            beam_width = 5
            root_logits = torch.randn(1, vocab_size, dtype=torch.float32)
            # Exact root tie between code 1 and code 3
            root_logits[0, 101] = 3.0
            root_logits[0, 103] = 3.0
            root_logits[0, 105] = 2.0

            base = torch.randn(vocab_size, dtype=torch.float32)
            base[108:116] = torch.tensor([1.0, -1.0, 2.5, -2.0, 2.5, -3.0, -4.0, -5.0])
            d2_by_a = {
                1: base.clone(),
                3: base.clone(),
                5: torch.randn(vocab_size, dtype=torch.float32),
            }
            d3_by_ab = {
                (a, b): torch.randn(vocab_size, dtype=torch.float32)
                for a in (1, 3, 5)
                for b in range(8)
                if constraint.level1_masks[a, b].item()
            }

            # Native 5-row D2 (2 rows -inf)
            g_native = BeamGroup(
                beam_width=beam_width,
                max_new_tokens=3,
                device="cpu",
                device_history=True,
            )
            g_native.trie_prefix_codes = torch.empty((1, 0), dtype=torch.int64)
            v1, t1 = constraint.topk_logprobs(
                [root_logits], g_native.trie_prefix_codes, 0, beam_width
            )
            self.assertEqual(int(torch.isfinite(v1).sum().item()), 3)
            self.assertEqual(int(torch.isneginf(v1).sum().item()), 2)
            sel1 = joint_select(
                g_native.frontier_cum_logprobs,
                v1,
                t1,
                g_native.stop_token_ids,
                beam_width,
                num_output_candidates=beam_width,
            )
            g_native.advance(sel1)
            g_native.trie_prefix_codes = constraint.advance_prefixes(
                g_native.trie_prefix_codes, sel1.parent_idx, sel1.next_tokens, 0
            )
            d2_native = torch.stack(
                [d2_by_a[a] for a in g_native.trie_prefix_codes[:, 0].tolist()]
            )
            v2, t2 = constraint.topk_logprobs(
                [d2_native], g_native.trie_prefix_codes, 1, beam_width
            )
            sel2 = joint_select(
                g_native.frontier_cum_logprobs,
                v2,
                t2,
                g_native.stop_token_ids,
                beam_width,
                num_output_candidates=beam_width,
            )
            g_native.advance(sel2)
            g_native.trie_prefix_codes = constraint.advance_prefixes(
                g_native.trie_prefix_codes, sel2.parent_idx, sel2.next_tokens, 1
            )
            d3_native = torch.stack(
                [d3_by_ab[tuple(r)] for r in g_native.trie_prefix_codes.tolist()]
            )
            v3, t3 = constraint.topk_logprobs(
                [d3_native], g_native.trie_prefix_codes, 2, beam_width
            )
            fsel = select_final_topk(g_native.frontier_cum_logprobs, v3, t3, beam_width)
            g_native.advance_final(fsel)
            res_native = g_native.finalize()

            # Compact 3-row D2 under sorted, reverse, and permute root orders
            for order in ("sorted", "reverse", "perm:42"):
                with envs.SGLANG_BEAM_ROOT_ORDER.override(order):
                    root_codes = ordered_valid_root_codes(constraint)
                rlp, rtok = root_logprobs_for_codes(
                    constraint, root_logits, root_codes, None
                )
                g_opt = BeamGroup(
                    beam_width=beam_width,
                    max_new_tokens=3,
                    device="cpu",
                    device_history=True,
                )
                sel1_opt = SelectResult(
                    next_tokens=rtok,
                    parent_idx=torch.zeros_like(rtok),
                    new_cum_logprobs=rlp,
                    num_survivors=torch.tensor(3, dtype=torch.int64),
                    fin_tokens=torch.zeros_like(rtok),
                    fin_parent_idx=torch.zeros_like(rtok),
                    fin_cum_logprobs=torch.zeros_like(rlp),
                    num_finished=torch.tensor(0, dtype=torch.int64),
                )
                g_opt.advance(sel1_opt)
                g_opt.trie_prefix_codes = root_codes.unsqueeze(1)
                d2_opt = torch.stack([d2_by_a[a] for a in root_codes.tolist()])
                self.assertEqual(d2_opt.shape[0], 3)
                v2_o, t2_o = constraint.topk_logprobs(
                    [d2_opt], g_opt.trie_prefix_codes, 1, beam_width
                )
                sel2_o = joint_select(
                    g_opt.frontier_cum_logprobs,
                    v2_o,
                    t2_o,
                    g_opt.stop_token_ids,
                    beam_width,
                    num_output_candidates=beam_width,
                )
                g_opt.advance(sel2_o)
                g_opt.trie_prefix_codes = constraint.advance_prefixes(
                    g_opt.trie_prefix_codes, sel2_o.parent_idx, sel2_o.next_tokens, 1
                )
                d3_opt = torch.stack(
                    [d3_by_ab[tuple(r)] for r in g_opt.trie_prefix_codes.tolist()]
                )
                v3_o, t3_o = constraint.topk_logprobs(
                    [d3_opt], g_opt.trie_prefix_codes, 2, beam_width
                )
                fsel_o = select_final_topk(
                    g_opt.frontier_cum_logprobs, v3_o, t3_o, beam_width
                )
                g_opt.advance_final(fsel_o)
                res_opt = g_opt.finalize()

                self.assertEqual(len(res_opt), beam_width)
                self.assertEqual(len({tuple(r.tokens) for r in res_opt}), beam_width)
                self.assertEqual(
                    [r.tokens for r in res_opt], [r.tokens for r in res_native]
                )
                for actual, expected in zip(res_opt, res_native, strict=True):
                    self.assertAlmostEqual(
                        actual.cum_logprob, expected.cum_logprob, places=5
                    )

    def test_d1_root_tie_under_permutation(self):
        with tempfile.TemporaryDirectory() as td:
            trie = _build_small_trie(Path(td))
            roots = torch.zeros(1, 160)
            _, tokens = trie.topk_logprobs(
                [roots], torch.empty(1, 0, dtype=torch.long), 0, 2
            )
            for order in ("sorted", "reverse", "perm:7"):
                with envs.SGLANG_BEAM_ROOT_ORDER.override(order):
                    codes = ordered_valid_root_codes(trie)
                plan = SimpleNamespace(
                    entries=[SimpleNamespace(num_branches=3, kept_branches=2)],
                    config=trie.config,
                    root_codes=codes,
                    projected_output_rows=3,
                    trie_levels=torch.tensor([0, 1, 1, 1]),
                )
                states = torch.cat((torch.zeros(1), codes.float())).reshape(-1, 1)
                kept, _, indices, _ = preprune_fused_hidden_states_before_lm_head(
                    states,
                    plan,
                    torch.zeros(160, 1),
                    100,
                    8,
                    lambda h, w: h @ w.T,
                    lambda x: x,
                )
                expected = tokens[0] - 100
                self.assertEqual(kept[1:, 0].tolist(), expected.tolist())
                self.assertEqual(codes[indices[0]].tolist(), expected.tolist())

    def test_pruning_outputs_are_owned_by_each_forward(self):
        with tempfile.TemporaryDirectory() as td:
            trie = _build_small_trie(Path(td))
            codes = torch.tensor([5, 3, 1])
            plan = SimpleNamespace(
                entries=[
                    SimpleNamespace(num_branches=3, kept_branches=k) for k in (2, 3)
                ],
                config=trie.config,
                root_codes=codes,
                projected_output_rows=7,
                trie_levels=torch.tensor([0, 1, 1, 1] * 2),
            )
            states = torch.arange(8).float().view(-1, 1)

            def run(scores):
                return preprune_fused_hidden_states_before_lm_head(
                    states,
                    plan,
                    torch.zeros(160, 1),
                    100,
                    8,
                    lambda h, w: scores,
                    lambda x: x,
                )

            first = torch.zeros(2, 8)
            first[0, codes] = torch.tensor([1.0, 2.0, 3.0])
            prev = run(first)
            cur = run(-first)
            self.assertEqual(prev[0].flatten().tolist(), [0, 3, 2, 4, 5, 6, 7])
            self.assertEqual(cur[0].flatten().tolist(), [0, 1, 2, 4, 5, 6, 7])
            self.assertEqual(prev[2][0].tolist(), [2, 1])
            self.assertEqual(cur[2][0].tolist(), [0, 1])
            self.assertEqual(cur[2][1].tolist(), [0, 1, 2])
            self.assertIs(prev[3], first)
            dead = torch.full_like(first, -torch.inf)
            dead[0, 5] = 1
            self.assertTrue(all(0 <= i < 3 for i in run(dead)[2][0].tolist()))

            plan.projected_output_rows = 8
            plan.entries[0].kept_branches = 3
            # No root can be pruned, so even the projection itself is skipped.
            kept, levels, selected, scores = run(None)
            self.assertIs(kept, states)
            self.assertIs(levels, plan.trie_levels)
            self.assertIsNone(selected)
            self.assertIsNone(scores)

    def test_multi_width_shared_context_graph_decompositions(self):
        mw = MultiWidthSharedContextInput(
            max_rows=7200,
            device="cpu",
            widths=(256, 1800),
            max_context_len=4096,
            max_decode_len=2,
        )
        # Pure D2, pure D3, and mixed D2+D3 sizes up to 7200 are unambiguously decomposed
        for g2, g3 in ((1, 0), (4, 0), (0, 1), (0, 4), (1, 1), (2, 3), (3, 2)):
            size = g2 * 256 + g3 * 1800
            self.assertTrue(mw.can_capture(size))
            meta = mw.prepare_capture_inputs(size)
            self.assertTrue(mw.can_replay(meta, graph_size=size))
            self.assertFalse(mw.can_replay(meta, graph_size=size + 256))

    def test_r_gt_w_c2_exact_parity_and_c1_joint_recall_upgrade(self):
        with tempfile.TemporaryDirectory() as td:
            constraint = _build_small_trie(Path(td))
            # R = 3 valid roots {1, 3, 5}, choose beam_width W = 2 (so R > W).
            beam_width = 2
            vocab_size = 160
            hidden_dim = 16
            torch.manual_seed(19)
            weight = torch.randn(vocab_size, hidden_dim, dtype=torch.float32)

            # Craft hidden states so root 1 = +4.0, root 3 = +3.5, root 5 = +3.0 at D1,
            # while root 5's child b=0 has a huge conditional logprob (+10.0) that beats
            # roots 1 and 3 on two-level joint score!
            # Standard W=2 beam search (and C2) prunes root 5 at D1; C1 rescues (a=5, b=0).
            root_hidden = torch.randn(1, hidden_dim, dtype=torch.float32)
            # Adjust weight rows 101, 103, 105 so dot(root_hidden, weight[100+c]) = desired
            norm_sq = float((root_hidden[0] @ root_hidden[0]).item())
            for code, target in ((1, 4.0), (3, 3.5), (5, 3.0)):
                weight[100 + code] = (target / norm_sq) * root_hidden[0]

            branch_hiddens = torch.randn(3, hidden_dim, dtype=torch.float32)
            # Boost child code b=0 (token 108 = 100 + 8 + 0) strongly along branch 2 (root 5)
            b2_norm_sq = float((branch_hiddens[2] @ branch_hiddens[2]).item())
            weight[108] = (12.0 / b2_norm_sq) * branch_hiddens[2]

            d3_by_ab = {
                (a, b): torch.randn(vocab_size, dtype=torch.float32)
                for a in (1, 3, 5)
                for b in range(8)
                if constraint.level1_masks[a, b].item()
            }

            root_logits = root_hidden @ weight.T
            branch_logits_all = branch_hiddens @ weight.T

            # 1) Native W=2 search (prunes R=3 -> W=2 at D1)
            g_nat = BeamGroup(
                beam_width=beam_width,
                max_new_tokens=3,
                device="cpu",
                device_history=True,
            )
            g_nat.trie_prefix_codes = torch.empty((1, 0), dtype=torch.int64)
            v1, t1 = constraint.topk_logprobs(
                [root_logits], g_nat.trie_prefix_codes, 0, beam_width
            )
            sel1 = joint_select(
                g_nat.frontier_cum_logprobs,
                v1,
                t1,
                g_nat.stop_token_ids,
                beam_width,
                num_output_candidates=beam_width,
            )
            g_nat.advance_frontier(sel1, tick=1)
            g_nat.trie_prefix_codes = constraint.advance_prefixes(
                g_nat.trie_prefix_codes, sel1.parent_idx, sel1.next_tokens, 0
            )
            self.assertEqual(g_nat.trie_prefix_codes[:, 0].tolist(), [1, 3])
            code_to_row = {1: 0, 3: 1, 5: 2}
            d2_nat = torch.stack(
                [
                    branch_logits_all[code_to_row[a]]
                    for a in g_nat.trie_prefix_codes[:, 0].tolist()
                ]
            )
            v2, t2 = constraint.topk_logprobs(
                [d2_nat], g_nat.trie_prefix_codes, 1, beam_width
            )
            sel2 = joint_select(
                g_nat.frontier_cum_logprobs,
                v2,
                t2,
                g_nat.stop_token_ids,
                beam_width,
                num_output_candidates=beam_width,
            )
            g_nat.advance_frontier(sel2, tick=2)
            g_nat.trie_prefix_codes = constraint.advance_prefixes(
                g_nat.trie_prefix_codes, sel2.parent_idx, sel2.next_tokens, 1
            )
            d3_nat = torch.stack(
                [d3_by_ab[tuple(r)] for r in g_nat.trie_prefix_codes.tolist()]
            )
            v3, t3 = constraint.topk_logprobs(
                [d3_nat], g_nat.trie_prefix_codes, 2, beam_width
            )
            fsel_nat = select_final_topk(
                g_nat.frontier_cum_logprobs, v3, t3, beam_width
            )
            g_nat.advance_final_frontier(fsel_nat, tick=3)
            self.assertTrue(g_nat.commit_pending())
            res_nat = g_nat.finalize()

            # 2) Arm C2 (fused_prefill_pruned): pre-LM-head prune R=3 -> W=2 under any root order
            for order in ("sorted", "reverse", "perm:99"):
                with envs.SGLANG_BEAM_ROOT_ORDER.override(order):
                    rcodes = ordered_valid_root_codes(constraint)
                order_map = [code_to_row[c] for c in rcodes.tolist()]
                pruned_in = torch.cat([root_hidden, branch_hiddens[order_map]], dim=0)
                z = torch.zeros(1, dtype=torch.int32)
                plan = FusedPrefillPlan(
                    entries=[
                        FusedPrefillRequestEntry(
                            req_idx=0,
                            prompt_len=4,
                            prefix_len=0,
                            prompt_extend_len=4,
                            prompt_q_start=0,
                            prompt_q_end=4,
                            branch_q_start=4,
                            branch_q_end=7,
                            num_branches=3,
                            beam_width=beam_width,
                            kept_branches=beam_width,
                        )
                    ],
                    prompt_num_tokens=4,
                    branch_num_tokens=3,
                    total_num_tokens=7,
                    root_codes=rcodes,
                    config=constraint.config,
                    positions=z.long(),
                    logits_select_indices=torch.arange(4, dtype=torch.int64),
                    trie_levels=torch.tensor([0, 1, 1, 1], dtype=torch.int64),
                    prompt_cache_seqlens_int32=z,
                    prompt_cu_seqlens_q=z,
                    prompt_cu_seqlens_k=z,
                    prompt_max_seqlen_q=4,
                    prompt_max_seqlen_k=4,
                    prompt_page_table=z.view(1, 1),
                    branch_row_indices=z.view(1, 1),
                    branch_context_slots=z,
                    branch_context_cu_seqlens=z,
                    branch_decode_slots=z.view(1, 1),
                    branch_decode_lens=z,
                    prune_before_lm_head=True,
                    projected_output_rows=1 + beam_width,
                )
                kept_h, kept_lvl, sel_b_idx, _ = (
                    preprune_fused_hidden_states_before_lm_head(
                        pruned_states=pruned_in,
                        plan=plan,
                        weight=weight,
                        token_start=100,
                        codebook_size=8,
                        project=lambda h, w: h @ w.T,
                        transform=lambda l: l,
                    )
                )
                self.assertEqual(kept_h.shape[0], 1 + beam_width)
                self.assertEqual(kept_lvl.tolist(), [0, 1, 1])
                kept_logits = kept_h @ weight.T
                active_rcodes = rcodes[sel_b_idx[0]]
                rlp, rtok = root_logprobs_for_codes(
                    constraint, kept_logits[:1], active_rcodes, None
                )
                g_c2 = BeamGroup(
                    beam_width=beam_width,
                    max_new_tokens=3,
                    device="cpu",
                    device_history=True,
                )
                g_c2.advance_frontier(
                    SelectResult(
                        next_tokens=rtok,
                        parent_idx=torch.zeros_like(rtok),
                        new_cum_logprobs=rlp,
                        num_survivors=torch.tensor(beam_width, dtype=torch.int64),
                        fin_tokens=torch.zeros_like(rtok),
                        fin_parent_idx=torch.zeros_like(rtok),
                        fin_cum_logprobs=torch.zeros_like(rlp),
                        num_finished=torch.tensor(0, dtype=torch.int64),
                    ),
                    tick=1,
                )
                g_c2.trie_prefix_codes = active_rcodes.unsqueeze(1)
                v2_c2, t2_c2 = constraint.topk_logprobs(
                    [kept_logits[1:]], g_c2.trie_prefix_codes, 1, beam_width
                )
                sel2_c2 = joint_select(
                    g_c2.frontier_cum_logprobs,
                    v2_c2,
                    t2_c2,
                    g_c2.stop_token_ids,
                    beam_width,
                    num_output_candidates=beam_width,
                )
                g_c2.advance_frontier(sel2_c2, tick=1)
                g_c2.trie_prefix_codes = constraint.advance_prefixes(
                    g_c2.trie_prefix_codes, sel2_c2.parent_idx, sel2_c2.next_tokens, 1
                )
                d3_c2 = torch.stack(
                    [d3_by_ab[tuple(r)] for r in g_c2.trie_prefix_codes.tolist()]
                )
                v3_c2, t3_c2 = constraint.topk_logprobs(
                    [d3_c2], g_c2.trie_prefix_codes, 2, beam_width
                )
                fsel_c2 = select_final_topk(
                    g_c2.frontier_cum_logprobs, v3_c2, t3_c2, beam_width
                )
                g_c2.advance_final_frontier(fsel_c2, tick=2)
                self.assertTrue(g_c2.commit_pending())
                res_c2 = g_c2.finalize()
                self.assertEqual(
                    [r.tokens for r in res_c2], [r.tokens for r in res_nat]
                )
                for rc, rn in zip(res_c2, res_nat):
                    self.assertAlmostEqual(rc.cum_logprob, rn.cum_logprob, places=5)

            # 3) Arm C1 (fused_prefill unpruned): evaluates all R=3 > W=2 roots in
            # device_history without corrupting _device_tokens[:beam_width] and
            # rescues root 5's high-scoring child (105, 108)!
            rcodes_all = ordered_valid_root_codes(constraint)
            rlp_all, rtok_all = root_logprobs_for_codes(
                constraint, root_logits, rcodes_all, None
            )
            g_c1 = BeamGroup(
                beam_width=beam_width,
                max_new_tokens=3,
                device="cpu",
                device_history=True,
            )
            g_c1.advance_frontier(
                SelectResult(
                    next_tokens=rtok_all,
                    parent_idx=torch.zeros_like(rtok_all),
                    new_cum_logprobs=rlp_all,
                    num_survivors=torch.tensor(3, dtype=torch.int64),
                    fin_tokens=torch.zeros_like(rtok_all),
                    fin_parent_idx=torch.zeros_like(rtok_all),
                    fin_cum_logprobs=torch.zeros_like(rlp_all),
                    num_finished=torch.tensor(0, dtype=torch.int64),
                ),
                tick=1,
            )
            g_c1.trie_prefix_codes = rcodes_all.unsqueeze(1)
            v2_c1, t2_c1 = constraint.topk_logprobs(
                [branch_logits_all], g_c1.trie_prefix_codes, 1, beam_width
            )
            sel2_c1 = joint_select(
                g_c1.frontier_cum_logprobs,
                v2_c1,
                t2_c1,
                g_c1.stop_token_ids,
                beam_width,
                num_output_candidates=beam_width,
            )
            g_c1.advance_frontier(sel2_c1, tick=1)
            g_c1.trie_prefix_codes = constraint.advance_prefixes(
                g_c1.trie_prefix_codes, sel2_c1.parent_idx, sel2_c1.next_tokens, 1
            )
            # Root 5 (code 5, token 105) was rank-3 at D1 (> W=2), yet C1 rescues (5, 0)!
            self.assertIn([5, 0], g_c1.trie_prefix_codes.tolist())
            d3_c1 = torch.stack(
                [d3_by_ab[tuple(r)] for r in g_c1.trie_prefix_codes.tolist()]
            )
            v3_c1, t3_c1 = constraint.topk_logprobs(
                [d3_c1], g_c1.trie_prefix_codes, 2, beam_width
            )
            fsel_c1 = select_final_topk(
                g_c1.frontier_cum_logprobs, v3_c1, t3_c1, beam_width
            )
            g_c1.advance_final_frontier(fsel_c1, tick=2)
            self.assertTrue(g_c1.commit_pending())
            res_c1 = g_c1.finalize()
            # Verify first token of rescued beam is strictly 105 (proving _commit_step
            # kept all R=3 D1 tokens rather than truncating to beam_width=2!)
            self.assertTrue(any(r.tokens[:2] == [105, 108] for r in res_c1))


if __name__ == "__main__":
    unittest.main()
