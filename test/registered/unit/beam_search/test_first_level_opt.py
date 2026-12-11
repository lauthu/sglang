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
    ordered_valid_root_codes,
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
        self.assertEqual(
            req_to_token[:, 4].tolist(), [200, 202, 200, 202, 202, 200]
        )

    def test_beam_group_active_width_and_extra_uncached_accounting(self):
        class _DummyLeader:
            def __init__(self, kv):
                self.kv = kv

        group = BeamGroup(beam_width=6, max_new_tokens=3, device="cpu", device_history=True)
        group.prompt_len = 10
        leader = _DummyLeader(
            kv=ReqKvInfo(kv_allocated_len=11, kv_committed_len=11)
        )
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
                beam_width=beam_width, max_new_tokens=3, device="cpu", device_history=True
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
            fsel = select_final_topk(
                g_native.frontier_cum_logprobs, v3, t3, beam_width
            )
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

                map_nat = {tuple(r.tokens): r.cum_logprob for r in res_native}
                map_opt = {tuple(r.tokens): r.cum_logprob for r in res_opt}
                self.assertEqual(set(map_nat.keys()), set(map_opt.keys()))
                for k_tok in map_nat:
                    self.assertAlmostEqual(map_nat[k_tok], map_opt[k_tok], places=5)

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


if __name__ == "__main__":
    unittest.main()
