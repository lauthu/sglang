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
"""CuTe-DSL Two-Stage MegaBeamSelection (Stage-1 projection + Stage-2 trie selection) tests."""

import unittest

import torch

from sglang.kernels.ops.gemm.trie_head_projection import (
    fused_trie_head_project,
    fused_trie_head_projection_supported,
)
from sglang.kernels.ops.gemm.vocab_head_projection import (
    fused_vocab_head_project,
    fused_vocab_head_projection_supported,
)
from sglang.kernels.ops.sampling.mega_beam_select import (
    cutedsl_select_trie_beams,
)
from sglang.kernels.ops.sampling.mega_vocab_select import (
    _compile_vocab_bookends,
    compute_vocab_row_stats,
    cutedsl_select_vocab_beams,
)
from sglang.srt.beam_search.fork import remap_kv_mapping
from sglang.srt.beam_search.joint_select import joint_select, select_final_topk
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint, _SparseLevel2
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

TOKEN_START = 1000


class TestMegaBeamSelect(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA is required")

    def test_stage1_projection_and_transforms(self):
        major, _ = torch.cuda.get_device_capability()
        if major not in (9, 10, 12):
            self.skipTest("CuTe-DSL Stage-1 targets SM90, SM100, and SM120")

        from quack.gemm_interface import gemm_out

        torch.manual_seed(0)
        rows, hidden, vocab, codebook = 256, 1024, 32768, 256
        x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((vocab, hidden), dtype=torch.bfloat16, device="cuda") * 0.02
        depths = torch.randint(0, 3, (rows,), dtype=torch.int64, device="cuda")

        self.assertTrue(fused_trie_head_projection_supported(x, w, depths, vocab))

        quack_logits = x.new_empty((rows, vocab))
        gemm_out(
            x,
            w.T,
            quack_logits,
            tuned=False,
            split_k=None,
            dynamic_scheduler=True,
        )
        cublas_logits = torch.matmul(x, w.T)
        row_idx = torch.arange(rows, device="cuda")

        for scale, softcap in [
            (None, None),
            (0.75, None),
            (None, 30.0),
            (0.75, 30.0),
        ]:
            sid_out, norm = fused_trie_head_project(
                x,
                w,
                depths,
                vocab_size=vocab,
                token_start=TOKEN_START,
                codebook_size=codebook,
                num_codebooks=3,
                logit_scale=scale,
                softcap=softcap,
            )

            ref_q = quack_logits.clone()
            ref_c = cublas_logits.clone()
            if scale is not None:
                ref_q.mul_(scale)
                ref_c.mul_(scale)
            ref_qf = ref_q.float()
            ref_cf = ref_c.float()
            if softcap is not None:
                ref_qf = softcap * torch.tanh(ref_qf / softcap)
                ref_cf = softcap * torch.tanh(ref_cf / softcap)

            ref_q_sid = ref_qf[:, TOKEN_START : TOKEN_START + 3 * codebook].view(
                rows, 3, codebook
            )[row_idx, depths]
            ref_c_sid = ref_cf[:, TOKEN_START : TOKEN_START + 3 * codebook].view(
                rows, 3, codebook
            )[row_idx, depths]
            ref_q_lse = torch.logsumexp(ref_qf, dim=-1)
            ref_c_lse = torch.logsumexp(ref_cf, dim=-1)

            if softcap is None:
                self.assertTrue(torch.equal(sid_out, ref_q_sid))
            else:
                self.assertTrue(torch.allclose(sid_out, ref_q_sid, atol=2e-5, rtol=0))
            self.assertTrue(
                torch.allclose(norm[:, 0] + norm[:, 1], ref_q_lse, atol=5e-6, rtol=0)
            )
            self.assertTrue(torch.allclose(sid_out, ref_c_sid, atol=2e-2, rtol=1e-2))
            self.assertTrue(
                torch.allclose(norm[:, 0] + norm[:, 1], ref_c_lse, atol=2e-3, rtol=1e-3)
            )

    def test_stage1_concurrent_projections_use_independent_counters(self):
        if torch.cuda.get_device_capability()[0] not in (9, 10, 12):
            self.skipTest("CuTe-DSL Stage-1 targets SM90, SM100, and SM120")

        # On SM90 the dynamic scheduler advances a mutable tile counter. A
        # shared counter lets streams consume each other's work assignments.
        torch.manual_seed(18)
        x = torch.randn((384, 1024), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((32768, 1024), dtype=torch.bfloat16, device="cuda")
        depths = torch.zeros(256, dtype=torch.int64, device="cuda")

        def project_trie():
            return fused_trie_head_project(
                x[:256],
                w,
                depths,
                vocab_size=16384,
                token_start=TOKEN_START,
                codebook_size=256,
                num_codebooks=3,
            )

        def project_vocab():
            out = torch.full((384, 32768), torch.nan, dtype=x.dtype, device=x.device)
            return fused_vocab_head_project(x, w, vocab_size=32768, out_logits=out)

        expected = [project_trie(), project_vocab()]
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
        for _ in range(4):
            with torch.cuda.stream(streams[0]):
                trie = project_trie()
            with torch.cuda.stream(streams[1]):
                vocab = project_vocab()
            for stream in streams:
                torch.cuda.current_stream().wait_stream(stream)
            for got, ref in zip((trie, vocab), expected, strict=True):
                self.assertTrue(torch.equal(got[0], ref[0]))
                self.assertTrue(torch.equal(got[1], ref[1]))

    def test_stage2_dense_mixed_widths_and_kv_remap(self):
        torch.manual_seed(1)
        widths = [16, 256, 64]
        size = 256
        depth = 1
        kv_len = 2
        prompt_len = 16
        total_rows = sum(widths)

        items = torch.randint(0, size, (50000, 3), device="cuda")
        root = torch.zeros(size, dtype=torch.bool, device="cuda")
        level1 = torch.zeros((size, size), dtype=torch.bool, device="cuda")
        level2 = torch.zeros((size * size, size), dtype=torch.bool, device="cuda")
        root[items[:, 0]] = True
        level1[items[:, 0], items[:, 1]] = True
        level2[items[:, 0] * size + items[:, 1], items[:, 2]] = True
        constraint = BeamTrieConstraint(
            config=TrieOutputHeadConfig(
                tensor_path="",
                token_start=TOKEN_START,
                codebook_size=size,
                num_codebooks=3,
            ),
            root_mask=root,
            level1_masks=level1,
            level2_masks=level2,
            level2_sparse=None,
            level_cardinalities=(int(root.sum()), int(level1.sum()), int(level2.sum())),
        )

        lead_logits = torch.randn(
            (len(widths), size), dtype=torch.float32, device="cuda"
        )
        tail_logits = torch.randn(
            (total_rows - len(widths), size), dtype=torch.float32, device="cuda"
        )
        lead_norm = torch.randn((len(widths), 2), dtype=torch.float32, device="cuda")
        tail_norm = torch.randn(
            (total_rows - len(widths), 2), dtype=torch.float32, device="cuda"
        )
        cum = -torch.rand(total_rows, dtype=torch.float32, device="cuda") * 5.0
        pref = items[:total_rows, :depth].contiguous()

        table_ref = torch.arange(
            (total_rows + 8) * (prompt_len + 8), dtype=torch.int32, device="cuda"
        ).view(total_rows + 8, prompt_len + 8)
        table_got = table_ref.clone()
        kv_rows = torch.arange(total_rows, dtype=torch.int64, device="cuda")

        tail_starts = []
        t_cur = 0
        for w in widths:
            tail_starts.append(t_cur)
            t_cur += w - 1

        got = cutedsl_select_trie_beams(
            leader_logits=lead_logits,
            leader_normalizer=lead_norm,
            leader_rows=list(range(len(widths))),
            tail_logits=tail_logits,
            tail_normalizer=tail_norm,
            tail_starts=tail_starts,
            beam_widths=widths,
            cum_logprobs=cum,
            prefix_codes=pref,
            depth=depth,
            codebook_size=size,
            token_start=TOKEN_START + depth * size,
            final=False,
            child_masks=level1,
            req_to_token=table_got,
            kv_rows=kv_rows,
            kv_starts=[prompt_len] * len(widths),
            kv_len=kv_len,
        )

        r_off = 0
        for g, w in enumerate(widths):
            pieces = [
                lead_logits[g : g + 1],
                tail_logits[tail_starts[g] : tail_starts[g] + w - 1],
            ]
            norms = [
                lead_norm[g : g + 1],
                tail_norm[tail_starts[g] : tail_starts[g] + w - 1],
            ]
            vals, toks = constraint.topk_logprobs(
                pieces, pref[r_off : r_off + w], depth, w, norms
            )
            sel = joint_select(
                cum[r_off : r_off + w],
                vals,
                toks,
                torch.empty(0, dtype=torch.int64, device="cuda"),
                w,
                num_output_candidates=w,
            )
            ref_prf = constraint.advance_prefixes(
                pref[r_off : r_off + w], sel.parent_idx[:w], sel.next_tokens[:w], depth
            )
            remap_kv_mapping(
                table_ref,
                rows=kv_rows[r_off : r_off + w],
                parent_idx=sel.parent_idx[:w],
                prefix_len=prompt_len,
                seq_len=prompt_len + kv_len,
            )
            sl = slice(got.offsets[g], got.offsets[g + 1])
            self.assertTrue(torch.equal(got.tokens[sl], sel.next_tokens[:w]))
            self.assertTrue(torch.equal(got.parent_idx[sl], sel.parent_idx[:w]))
            self.assertTrue(torch.equal(got.prefix_codes[sl], ref_prf))
            self.assertTrue(torch.equal(got.cum_logprobs[sl], sel.new_cum_logprobs[:w]))
            r_off += w

        self.assertTrue(torch.equal(table_got, table_ref))

    def test_ties_and_fewer_valid_candidates_than_width(self):
        torch.manual_seed(2)
        size, width = 256, 256
        # Six finite children. One additional on-trie token is masked by the model.
        masks = torch.zeros((size, size), dtype=torch.bool, device="cuda")
        masks[0, 17] = True
        masks[0, 18] = True
        masks[1, 42] = True
        pref = torch.full((width, 1), 2, dtype=torch.int64, device="cuda")
        pref[:3, 0] = 0
        pref[3:6, 0] = 1

        lead_logits = torch.zeros((1, size), dtype=torch.float32, device="cuda")
        tail_logits = torch.zeros((width - 1, size), dtype=torch.float32, device="cuda")
        lead_logits[0, 18] = -torch.inf
        tail_logits[:2, 18] = -torch.inf
        lead_norm = torch.zeros((1, 2), dtype=torch.float32, device="cuda")
        tail_norm = torch.zeros((width - 1, 2), dtype=torch.float32, device="cuda")
        cum = torch.zeros(width, dtype=torch.float32, device="cuda")

        got = cutedsl_select_trie_beams(
            leader_logits=lead_logits,
            leader_normalizer=lead_norm,
            leader_rows=[0],
            tail_logits=tail_logits,
            tail_normalizer=tail_norm,
            tail_starts=[0],
            beam_widths=[width],
            cum_logprobs=cum,
            prefix_codes=pref,
            depth=1,
            codebook_size=size,
            token_start=TOKEN_START + size,
            final=False,
            child_masks=masks,
        )

        # First 6 winners must be finite (0.0) with codes 17 (rows 0..2) then 42 (rows 3..5) in flat order!
        self.assertEqual(int((~torch.isneginf(got.cum_logprobs)).sum().item()), 6)
        self.assertEqual(got.parent_idx[:6].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(
            got.tokens[:6].tolist(),
            [TOKEN_START + size + 17] * 3 + [TOKEN_START + size + 42] * 3,
        )
        # Every `-inf` fallback beam must pick the valid on-trie fallback token of its chosen parent row!
        self.assertTrue(torch.all(torch.isneginf(got.cum_logprobs[6:])))
        for p_id, tok_id in zip(
            got.parent_idx[6:].tolist(), got.tokens[6:].tolist(), strict=True
        ):
            expected_code = 17 if p_id < 3 else (42 if p_id < 6 else 0)
            self.assertEqual(tok_id, TOKEN_START + size + expected_code)

    def test_sparse_level2_and_cuda_graph_replay(self):
        torch.manual_seed(3)
        size, width = 1024, 256
        n_pairs = 2000
        ab_keys = (
            torch.randperm(size * size, device="cuda")[:n_pairs]
            .sort()
            .values.to(torch.int32)
        )
        deg = torch.randint(2, 24, (n_pairs,), device="cuda", dtype=torch.int32)
        offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device="cuda"),
                deg.cumsum(0, dtype=torch.int32),
            ]
        )
        max_ch = int(deg.max().item())
        base_c = (
            torch.rand((n_pairs, 32), device="cuda")
            .argsort(dim=-1)[:, :24]
            .sort(dim=-1)
            .values.to(torch.int16)
        )
        vals_csr = base_c[
            torch.arange(24, device="cuda")[None, :] < deg[:, None]
        ].contiguous()
        sparse_l2 = _SparseLevel2(
            keys=ab_keys, offsets=offsets, values=vals_csr, max_children=max_ch
        )

        root = torch.ones(size, dtype=torch.bool, device="cuda")
        level1 = torch.ones((size, size), dtype=torch.bool, device="cuda")
        constraint = BeamTrieConstraint(
            config=TrieOutputHeadConfig(
                tensor_path="",
                token_start=TOKEN_START,
                codebook_size=size,
                num_codebooks=3,
            ),
            root_mask=root,
            level1_masks=level1,
            level2_masks=None,
            level2_sparse=sparse_l2,
            level_cardinalities=(size, size * size, int(vals_csr.numel())),
        )

        chosen = ab_keys[torch.randint(0, n_pairs, (width,), device="cuda")].long()
        pref = torch.stack([chosen // size, chosen % size], dim=-1).contiguous()
        lead_logits = torch.randn((1, size), dtype=torch.float32, device="cuda")
        tail_logits = torch.randn((width - 1, size), dtype=torch.float32, device="cuda")
        lead_norm = torch.randn((1, 2), dtype=torch.float32, device="cuda")
        tail_norm = torch.randn((width - 1, 2), dtype=torch.float32, device="cuda")
        cum = -torch.rand(width, dtype=torch.float32, device="cuda") * 4.0

        sparse_tuple = (ab_keys, offsets, vals_csr, max_ch)

        def call_sel():
            return cutedsl_select_trie_beams(
                leader_logits=lead_logits,
                leader_normalizer=lead_norm,
                leader_rows=[0],
                tail_logits=tail_logits,
                tail_normalizer=tail_norm,
                tail_starts=[0],
                beam_widths=[width],
                cum_logprobs=cum,
                prefix_codes=pref,
                depth=2,
                codebook_size=size,
                token_start=TOKEN_START + 2 * size,
                final=True,
                sparse_csr=sparse_tuple,
            )

        # Warmup, then capture & replay 3 times to verify self-resetting counters!
        call_sel()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            got = call_sel()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()

        vals, toks = constraint.topk_logprobs(
            [lead_logits, tail_logits], pref, 2, width, [lead_norm, tail_norm]
        )
        ref = select_final_topk(cum, vals, toks, width)
        self.assertTrue(torch.equal(got.tokens, ref.tokens))
        self.assertTrue(torch.equal(got.parent_idx, ref.parent_idx))
        self.assertTrue(torch.equal(got.cum_logprobs, ref.cum_logprobs))

    def test_wide_dense_codebook_c8192_flat_tile_pruning(self):
        torch.manual_seed(4)
        size, width = 8192, 512
        masks = torch.zeros((size, size), dtype=torch.bool, device="cuda")
        edges_a = torch.randint(0, size, (24000,), device="cuda")
        edges_b = torch.randint(0, size, (24000,), device="cuda")
        masks[edges_a, edges_b] = True
        masks[:, 0] = True
        pref = torch.randint(0, size, (width, 1), dtype=torch.int64, device="cuda")
        lead_logits = torch.randn((1, size), dtype=torch.float32, device="cuda")
        tail_logits = torch.randn((width - 1, size), dtype=torch.float32, device="cuda")
        lead_norm = torch.randn((1, 2), dtype=torch.float32, device="cuda")
        tail_norm = torch.randn((width - 1, 2), dtype=torch.float32, device="cuda")
        cum = -torch.rand(width, dtype=torch.float32, device="cuda") * 3.0

        def call_wide():
            return cutedsl_select_trie_beams(
                leader_logits=lead_logits,
                leader_normalizer=lead_norm,
                leader_rows=[0],
                tail_logits=tail_logits,
                tail_normalizer=tail_norm,
                tail_starts=[0],
                beam_widths=[width],
                cum_logprobs=cum,
                prefix_codes=pref,
                depth=1,
                codebook_size=size,
                token_start=TOKEN_START + size,
                final=False,
                child_masks=masks,
            )

        call_wide()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            got = call_wide()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()

        row_masks = masks[pref[:, 0]]
        all_logits = torch.cat([lead_logits, tail_logits])
        all_norm = torch.cat([lead_norm, tail_norm])
        cands = all_logits.masked_fill(~row_masks, -float("inf"))
        fb = row_masks.to(torch.int64).argmax(dim=-1, keepdim=True)
        v, t = torch.topk(cands, width, dim=-1)
        t = torch.where(torch.isneginf(v), fb, t)
        vals = (v - all_norm[:, :1]) - all_norm[:, 1:]
        toks = t + (TOKEN_START + size)
        ref = joint_select(
            cum,
            vals,
            toks,
            torch.empty(0, dtype=torch.int64, device="cuda"),
            width,
            width,
        )
        self.assertTrue(torch.equal(got.tokens, ref.next_tokens[:width]))
        self.assertTrue(torch.equal(got.parent_idx, ref.parent_idx[:width]))
        self.assertTrue(torch.equal(got.cum_logprobs, ref.new_cum_logprobs[:width]))

    def test_vocab_stage1_and_stage2_with_stops_ties_and_kv_remap(self):
        major, _ = torch.cuda.get_device_capability()
        if major not in (9, 10, 12):
            self.skipTest("CuTe-DSL Stage-1 targets SM90, SM100, and SM120")

        torch.manual_seed(5)
        vocab = 32776  # non-multiple of 128 tests tail-tile column guard
        hidden = 1024
        widths = [8, 128, 32]
        num_groups = len(widths)
        total_rows = sum(widths)
        prompt_len, kv_len = 12, 3

        w = torch.randn((vocab, hidden), dtype=torch.bfloat16, device="cuda") * 0.02
        lead_h = torch.randn((num_groups, hidden), dtype=torch.bfloat16, device="cuda")
        tail_h = torch.randn(
            (total_rows - num_groups, hidden), dtype=torch.bfloat16, device="cuda"
        )
        self.assertTrue(fused_vocab_head_projection_supported(lead_h, w, vocab))

        lead_l, lead_nt = fused_vocab_head_project(lead_h, w, vocab_size=vocab)
        tail_l, tail_nt = fused_vocab_head_project(tail_h, w, vocab_size=vocab)

        # Boost distinct BF16 stop tokens on group 0 and kill rows 1..7 so `< W` survivors occur.
        for c_stop in range(10, 35):
            lead_l[0, c_stop] = 45.0 - 0.25 * (c_stop - 10)
        lead_nt = compute_vocab_row_stats(lead_l)
        cum = -torch.rand(total_rows, dtype=torch.float32, device="cuda") * 4.0
        cum[1:8] = -float("inf")

        stops = [
            torch.arange(10, 35, dtype=torch.int64, device="cuda"),
            torch.empty(0, dtype=torch.int64, device="cuda"),
            torch.tensor([0, 7, 250], dtype=torch.int64, device="cuda"),
        ]
        table_ref = torch.arange(
            (total_rows + 8) * (prompt_len + 8), dtype=torch.int32, device="cuda"
        ).view(total_rows + 8, prompt_len + 8)
        table_got = table_ref.clone()
        kv_rows = torch.arange(total_rows, dtype=torch.int64, device="cuda")

        tail_starts = []
        t_cur = 0
        for width in widths:
            tail_starts.append(t_cur)
            t_cur += width - 1

        got = cutedsl_select_vocab_beams(
            leader_logits=lead_l,
            leader_normalizer=lead_nt,
            leader_rows=list(range(num_groups)),
            tail_logits=tail_l,
            tail_normalizer=tail_nt,
            tail_starts=tail_starts,
            beam_widths=widths,
            cum_logprobs=cum,
            first_step=False,
            final=False,
            stop_token_ids=stops,
            req_to_token=table_got,
            kv_rows=kv_rows,
            kv_starts=[prompt_len] * num_groups,
            kv_len=kv_len,
        )

        r_off = 0
        for g, width in enumerate(widths):
            pieces = [
                lead_l[g : g + 1],
                tail_l[tail_starts[g] : tail_starts[g] + width - 1],
            ]
            vals, toks = [], []
            for p in pieces:
                xf = p.float()
                lse = torch.logsumexp(xf, dim=-1, keepdim=True)
                v, t = torch.topk(xf, 2 * width, dim=-1)
                vals.append(v - lse)
                toks.append(t)
            ref = joint_select(
                cum[r_off : r_off + width],
                torch.cat(vals),
                torch.cat(toks),
                stops[g],
                width,
                2 * width,
            )
            remap_kv_mapping(
                table_ref,
                rows=kv_rows[r_off : r_off + width],
                parent_idx=ref.parent_idx[:width],
                prefix_len=prompt_len,
                seq_len=prompt_len + kv_len,
            )
            sl = slice(got.offsets[g], got.offsets[g + 1])
            sl2 = slice(got.cand_2w_offsets[g], got.cand_2w_offsets[g + 1])
            self.assertEqual(
                int(got.num_survivors[g].item()), int(ref.num_survivors.item())
            )
            self.assertEqual(
                int(got.num_finished[g].item()), int(ref.num_finished.item())
            )
            self.assertTrue(torch.equal(got.tokens[sl], ref.next_tokens[:width]))
            self.assertTrue(torch.equal(got.parent_idx[sl], ref.parent_idx[:width]))
            self.assertTrue(
                torch.allclose(
                    got.cum_logprobs[sl],
                    ref.new_cum_logprobs[:width],
                    atol=5e-6,
                    rtol=0,
                )
            )
            self.assertTrue(torch.equal(got.fin_tokens[sl2], ref.fin_tokens))
            self.assertTrue(torch.equal(got.fin_parent_idx[sl2], ref.fin_parent_idx))
            self.assertTrue(
                torch.allclose(
                    got.fin_cum_logprobs[sl2],
                    ref.fin_cum_logprobs,
                    atol=5e-6,
                    rtol=0,
                )
            )
            r_off += width

        self.assertTrue(torch.equal(table_got, table_ref))

        # Pathological 100% all-ties (> 256 equal items in 22-bit bucket): must return
        # `w_tie` distinct `(parent, token)` pairs with exact tied score without hanging.
        w_tie = 32
        z_lead = torch.zeros((1, vocab), dtype=torch.bfloat16, device="cuda")
        z_tail = torch.zeros((w_tie - 1, vocab), dtype=torch.bfloat16, device="cuda")
        z_cum = torch.zeros(w_tie, dtype=torch.float32, device="cuda")
        got_tie = cutedsl_select_vocab_beams(
            leader_logits=z_lead,
            leader_rows=[0],
            tail_logits=z_tail,
            tail_starts=[0],
            beam_widths=[w_tie],
            cum_logprobs=z_cum,
            first_step=False,
            final=True,
        )
        pairs = set(zip(got_tie.parent_idx.tolist(), got_tie.tokens.tolist()))
        self.assertEqual(len(pairs), w_tie)
        ref_lse = -torch.log(torch.tensor(float(vocab), device="cuda"))
        self.assertTrue(torch.allclose(got_tie.cum_logprobs, ref_lse, atol=5e-6))

    def test_trie_prefill_ranks_raw_logits_before_normalizing(self):
        # The lower row has three distinct BF16 logits that tie after normalization.
        # Group order differs from leader row order and the second width exceeds C.
        logits = torch.tensor(
            [[1.0, 0.0, 2.0, 6.0], [0.0, 2**-24, 2**-23, 6.0]],
            device="cuda",
            dtype=torch.bfloat16,
        )
        norm = torch.tensor([[1.0, 7.0], [0.0, 9.0]], device="cuda")
        mask = torch.tensor([[True, True, True, False]], device="cuda")
        got = cutedsl_select_trie_beams(
            leader_logits=logits,
            leader_normalizer=norm,
            leader_rows=[1, 0],
            beam_widths=[2, 5],
            cum_logprobs=torch.tensor([0.0, -1.0], device="cuda"),
            prefix_codes=torch.empty((2, 0), dtype=torch.int64, device="cuda"),
            depth=0,
            codebook_size=4,
            token_start=TOKEN_START,
            final=False,
            child_masks=mask,
        )
        self.assertEqual((got.tokens - TOKEN_START).tolist(), [2, 1, 2, 0, 1, 0, 2])
        self.assertTrue(torch.equal(got.prefix_codes[:, 0], got.tokens - TOKEN_START))
        self.assertEqual(
            got.cum_logprobs.tolist(),
            [-9.0, -9.0, -7.0, -8.0, -9.0, -torch.inf, -torch.inf],
        )

    def test_decode_leader_outside_tail_rows(self):
        # Only the last leader in a mixed batch has a beam tail.
        logits = torch.zeros((129, 256), dtype=torch.float32, device="cuda")
        logits[-1, 10] = 5
        tail = torch.zeros((1, 256), dtype=torch.float32, device="cuda")
        tail[0, 21] = 5
        kwargs = dict(
            leader_logits=logits,
            leader_rows=[128],
            tail_logits=tail,
            tail_starts=[0],
            beam_widths=[2],
            cum_logprobs=torch.tensor([0.0, -0.25], device="cuda"),
            final=True,
        )
        vocab = cutedsl_select_vocab_beams(**kwargs)
        trie = cutedsl_select_trie_beams(
            **kwargs,
            leader_normalizer=compute_vocab_row_stats(logits)[:, :2],
            tail_normalizer=compute_vocab_row_stats(tail)[:, :2],
            prefix_codes=torch.zeros((2, 1), dtype=torch.int64, device="cuda"),
            depth=1,
            codebook_size=256,
            token_start=TOKEN_START,
            child_masks=torch.ones((256, 256), dtype=torch.bool, device="cuda"),
        )
        self.assertEqual(vocab.tokens.tolist(), [10, 21])
        self.assertEqual((trie.tokens - TOKEN_START).tolist(), [10, 21])
        for result in (vocab, trie):
            self.assertEqual(result.parent_idx.tolist(), [0, 1])

    def test_vocab_cutoff_ties_respect_token_ids_across_tiles(self):
        # Tile 2 has the largest maximum and expands first. Its zero scores
        # must not displace lower token IDs from the two earlier tiles.
        logits = torch.zeros((4, 384), dtype=torch.float32, device="cuda")
        logits[0, 256] = 1
        cum = torch.tensor([0.0, -100.0, -100.0, -100.0], device="cuda")
        for first_step in (True, False):
            with self.subTest(first_step=first_step):
                got = cutedsl_select_vocab_beams(
                    leader_logits=logits[:1],
                    leader_rows=[0],
                    tail_logits=None if first_step else logits[1:],
                    tail_starts=None if first_step else [0],
                    beam_widths=[4],
                    cum_logprobs=cum[:1] if first_step else cum,
                    first_step=first_step,
                    final=False,
                    stop_token_ids=[torch.tensor([0], device="cuda")],
                )
                self.assertEqual(got.tokens.tolist(), [256, 1, 2, 3])
                self.assertEqual(got.parent_idx.tolist(), [0] * 4)
                self.assertEqual(got.num_finished.tolist(), [1])
                self.assertEqual(got.fin_tokens[0].item(), 0)

    def test_vocab_prefill_ranks_before_normalization(self):
        # The 128 raw logits are distinct but round to one log probability.
        logits = torch.arange(128, dtype=torch.float32, device="cuda") * 2**-30
        got = cutedsl_select_vocab_beams(
            leader_logits=torch.stack([torch.zeros_like(logits), logits]),
            leader_rows=[1],
            beam_widths=[2],
            cum_logprobs=torch.zeros(1, device="cuda"),
            first_step=True,
            final=False,
            stop_token_ids=[torch.arange(4, device="cuda")],
        )
        self.assertEqual(got.num_survivors.tolist(), [2])
        self.assertEqual(got.num_finished.tolist(), [0])
        self.assertEqual(got.tokens.tolist(), [127, 126])
        torch.testing.assert_close(
            got.cum_logprobs, logits.log_softmax(0)[got.tokens], rtol=0, atol=1e-6
        )

    def test_stage1_common_logit_shift_preserves_parent_order(self):
        if torch.cuda.get_device_capability()[0] not in (9, 10, 12):
            self.skipTest("CuTe-DSL Stage-1 targets SM90, SM100, and SM120")

        # Row 1 is row 0 plus 256. Rounding absolute LSE to FP32 before
        # subtracting the max reverses the ranking of these two parents.
        x = torch.eye(128, 1024, dtype=torch.bfloat16, device="cuda")
        w = torch.zeros_like(x)
        w[:, 0], w[0, 0] = -4, 0
        w[:, 1], w[1, 1] = 252, 256
        logits, vocab_stats = fused_vocab_head_project(x, w, vocab_size=128)
        _, trie_stats = fused_trie_head_project(
            x,
            w,
            torch.zeros(128, dtype=torch.int64, device="cuda"),
            vocab_size=128,
            token_start=0,
            codebook_size=32,
            num_codebooks=3,
        )
        maxima = logits[:2].float().amax(1)
        cum = torch.tensor([-1.0, -1.000008], device="cuda")
        ref = cum - torch.logsumexp(logits[:2].float() - maxima[:, None], dim=1)
        for stats in (vocab_stats, trie_stats):
            got = cum + ((maxima - stats[:2, 0]) - stats[:2, 1])
            self.assertEqual(got.argmax().item(), ref.argmax().item())
            # A common shift must leave the relative normalizer bit-identical.
            # On SM100 the original projection rounds both rows 1.43e-6
            # away from ATen. Check the shift independently of that offset.
            self.assertTrue(torch.equal(stats[:2, 0], maxima))
            self.assertTrue(torch.equal(stats[0, 1], stats[1, 1]))
            sm100 = torch.cuda.get_device_capability() == (10, 0)
            torch.testing.assert_close(got, ref, atol=2e-6 if sm100 else 1e-6, rtol=0)

    def test_vocab_compile_cache_stays_constant_across_128_kv_steps(self):
        """Advancing `kv_len` across 128 decode steps must reuse a single compiled bookend
        pair rather than triggering O(max_new_tokens) CuTe-DSL JIT recompilations."""
        vocab, width, max_steps = 4096, 16, 128
        logits = torch.randn((width, vocab), dtype=torch.bfloat16, device="cuda")
        cum = -torch.rand(width, dtype=torch.float32, device="cuda")
        table = torch.arange(
            width * (max_steps + 16), dtype=torch.int32, device="cuda"
        ).view(width, max_steps + 16)
        kv_rows = torch.arange(width, dtype=torch.int64, device="cuda")

        _compile_vocab_bookends.cache_clear()
        for kv_len in range(1, max_steps + 1):
            got = cutedsl_select_vocab_beams(
                leader_logits=logits[:1],
                leader_rows=[0],
                tail_logits=logits[1:],
                tail_starts=[0],
                beam_widths=[width],
                cum_logprobs=cum,
                first_step=False,
                final=False,
                req_to_token=table,
                kv_rows=kv_rows,
                kv_starts=[8],
                kv_len=kv_len,
            )
        self.assertEqual(_compile_vocab_bookends.cache_info().currsize, 1)
        self.assertEqual(_compile_vocab_bookends.cache_info().misses, 1)
        # Earlier iterations did not touch this column. Check that the cached
        # kernel uses the runtime length for the last copy.
        last = 8 + max_steps - 1
        expected = got.parent_idx * table.shape[1] + last
        self.assertTrue(torch.equal(table[:, last], expected))

    def test_unaligned_dense_codebook_c129_cross_tile_winner(self):
        """Dense codebook_size not divisible by 16 (`C=129, W=32, depth=1`) must not drop
        a winner straddling the 4096-candidate flat-tile boundary (`31 * 129 + 97 == 4096`).
        """
        size, width, depth = 129, 32, 1
        masks = torch.ones((size, size), dtype=torch.bool, device="cuda")
        pref = torch.arange(width, dtype=torch.int64, device="cuda").view(width, 1)
        all_logits = torch.full(
            (width, size), -20.0, dtype=torch.float32, device="cuda"
        )
        # Place 31 runner-up candidates inside flat tile 0 (`flat < 4096`).
        for r in range(31):
            all_logits[r, 2] = 5.0 - 0.05 * r
        # Place the unique global top-1 candidate at parent 31, col 97 (`31 * 129 + 97 == 4096`, tile 1).
        all_logits[31, 97] = 25.0
        lead_logits, tail_logits = all_logits[:1], all_logits[1:]
        lead_norm = torch.zeros((1, 2), dtype=torch.float32, device="cuda")
        tail_norm = torch.zeros((width - 1, 2), dtype=torch.float32, device="cuda")
        cum = torch.zeros(width, dtype=torch.float32, device="cuda")

        got = cutedsl_select_trie_beams(
            leader_logits=lead_logits,
            leader_normalizer=lead_norm,
            leader_rows=[0],
            tail_logits=tail_logits,
            tail_normalizer=tail_norm,
            tail_starts=[0],
            beam_widths=[width],
            cum_logprobs=cum,
            prefix_codes=pref,
            depth=depth,
            codebook_size=size,
            token_start=TOKEN_START + size,
            final=False,
            child_masks=masks,
        )

        v, t = torch.topk(all_logits, width, dim=-1)
        ref = joint_select(
            cum,
            v,
            t + (TOKEN_START + size),
            torch.empty(0, dtype=torch.int64, device="cuda"),
            width,
            width,
        )
        self.assertEqual(int(got.parent_idx[0].item()), 31)
        self.assertEqual(int(got.tokens[0].item()), TOKEN_START + size + 97)
        self.assertTrue(torch.equal(got.tokens, ref.next_tokens[:width]))
        self.assertTrue(torch.equal(got.parent_idx, ref.parent_idx[:width]))
        self.assertTrue(torch.equal(got.cum_logprobs, ref.new_cum_logprobs[:width]))

    def test_async_burst_descriptors_dual_streams_and_cutoff_tie_determinism(self):
        """1) >= 9 queued async descriptors behind a busy stream must not overwrite H2D staging;
        2) dual concurrent streams with distinct group layouts must not clobber workspaces;
        3) > 256 tied cutoff candidates with EOS stop tokens must match deterministically across
        independent rank/stream executions."""
        torch.manual_seed(8)
        size = 256
        masks = torch.ones((size, size), dtype=torch.bool, device="cuda")

        # 1. Queue 12 distinct descriptor layouts behind a busy matmul on one stream.
        cases = []
        for idx in range(12):
            w = 8 + 4 * idx
            logits = torch.randn((w, size), dtype=torch.float32, device="cuda")
            norm = torch.zeros((w, 2), dtype=torch.float32, device="cuda")
            cum = -torch.rand(w, dtype=torch.float32, device="cuda")
            pref = torch.zeros((w, 1), dtype=torch.int64, device="cuda")
            cases.append((w, logits, norm, cum, pref))

        busy_a = torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda")
        busy_b = torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda")
        _ = torch.mm(busy_a, busy_b)
        outs = [
            cutedsl_select_trie_beams(
                leader_logits=lg[:1],
                leader_normalizer=nm[:1],
                leader_rows=[0],
                tail_logits=lg[1:],
                tail_normalizer=nm[1:],
                tail_starts=[0],
                beam_widths=[w],
                cum_logprobs=cm,
                prefix_codes=pf,
                depth=1,
                codebook_size=size,
                token_start=TOKEN_START,
                final=True,
                child_masks=masks,
            )
            for (w, lg, nm, cm, pf) in cases
        ]
        torch.cuda.synchronize()
        for (w, lg, _, cm, _), got in zip(cases, outs, strict=True):
            v, t = torch.topk(lg, w, dim=-1)
            ref = select_final_topk(cm, v, t + TOKEN_START, w)
            self.assertTrue(torch.equal(got.tokens, ref.tokens))
            self.assertTrue(torch.equal(got.parent_idx, ref.parent_idx))

        # 2. Dual non-default streams with distinct group layouts + > 256 cutoff ties + EOS stops
        vocab, w_rank = 4096, 64
        # All 64 * 4096 = 262,144 candidates tie in the same 22-bit bucket (> 256 overflow),
        # with stop tokens sprinkled among the lowest token IDs so survivor/finished split
        # depends on deterministic tie order!
        tie_logits = torch.zeros((w_rank, vocab), dtype=torch.bfloat16, device="cuda")
        tie_cum = torch.zeros(w_rank, dtype=torch.float32, device="cuda")
        stops = [torch.tensor([1, 3, 5, 7, 9], dtype=torch.int64, device="cuda")]
        kv_rows = torch.arange(w_rank, dtype=torch.int64, device="cuda")
        base_table = torch.arange(w_rank * 16, dtype=torch.int32, device="cuda").view(
            w_rank, 16
        )
        tab_s1 = base_table.clone()
        tab_s2 = base_table.clone()

        # Concurrent different-layout background stream workload
        other_l = torch.randn((16, vocab), dtype=torch.bfloat16, device="cuda")
        other_c = -torch.rand(16, dtype=torch.float32, device="cuda")

        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()
        s3 = torch.cuda.Stream()
        for stream in (s1, s2, s3):
            stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s1):
            r1 = cutedsl_select_vocab_beams(
                leader_logits=tie_logits[:1],
                leader_rows=[0],
                tail_logits=tie_logits[1:],
                tail_starts=[0],
                beam_widths=[w_rank],
                cum_logprobs=tie_cum,
                first_step=False,
                final=False,
                stop_token_ids=stops,
                req_to_token=tab_s1,
                kv_rows=kv_rows,
                kv_starts=[4],
                kv_len=3,
            )
        with torch.cuda.stream(s3):
            other_got = cutedsl_select_vocab_beams(
                leader_logits=other_l[:1],
                leader_rows=[0],
                tail_logits=other_l[1:],
                tail_starts=[0],
                beam_widths=[16],
                cum_logprobs=other_c,
                first_step=False,
                final=True,
            )
        with torch.cuda.stream(s2):
            r2 = cutedsl_select_vocab_beams(
                leader_logits=tie_logits[:1],
                leader_rows=[0],
                tail_logits=tie_logits[1:],
                tail_starts=[0],
                beam_widths=[w_rank],
                cum_logprobs=tie_cum,
                first_step=False,
                final=False,
                stop_token_ids=stops,
                req_to_token=tab_s2,
                kv_rows=kv_rows,
                kv_starts=[4],
                kv_len=3,
            )
        torch.cuda.synchronize()

        # Verify rank-1 (`s1`) and rank-2 (`s2`) produce bit-identical tokens, parents,
        # finished/survivor counts, and `req_to_token` KV tables on > 256 ties + EOS!
        expected_stops = stops[0].tolist()
        live = [i for i in range(2 * w_rank) if i not in expected_stops]
        self.assertEqual(r1.tokens.tolist(), live[:w_rank])
        self.assertEqual(r1.num_finished.tolist(), [len(expected_stops)])
        self.assertEqual(r1.fin_tokens[: len(expected_stops)].tolist(), expected_stops)
        self.assertTrue(torch.equal(r1.tokens, r2.tokens))
        self.assertTrue(torch.equal(r1.parent_idx, r2.parent_idx))
        self.assertTrue(torch.equal(r1.num_survivors, r2.num_survivors))
        self.assertTrue(torch.equal(r1.num_finished, r2.num_finished))
        self.assertTrue(torch.equal(r1.fin_tokens, r2.fin_tokens))
        self.assertTrue(torch.equal(r1.fin_parent_idx, r2.fin_parent_idx))
        self.assertTrue(torch.equal(tab_s1, tab_s2))

        # Verify `s3` concurrent stream matches serial reference.
        serial_ref = cutedsl_select_vocab_beams(
            leader_logits=other_l[:1],
            leader_rows=[0],
            tail_logits=other_l[1:],
            tail_starts=[0],
            beam_widths=[16],
            cum_logprobs=other_c,
            first_step=False,
            final=True,
        )
        self.assertTrue(torch.equal(other_got.tokens, serial_ref.tokens))
        self.assertTrue(torch.equal(other_got.parent_idx, serial_ref.parent_idx))


if __name__ == "__main__":
    unittest.main(verbosity=3)
