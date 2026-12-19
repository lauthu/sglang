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
"""CuTe DSL beam projection, normalization and transform tests."""

import unittest

import torch

from sglang.kernels.ops.gemm.trie_head_projection import (
    fused_trie_head_project,
    fused_trie_head_projection_supported,
    merge_tile_stats,
)
from sglang.kernels.ops.gemm.vocab_head_projection import (
    fused_vocab_head_project,
    fused_vocab_head_projection_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

TOKEN_START = 1000


class TestBeamHeadProjection(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA is required")

    def test_projection_requires_same_device(self):
        x = torch.empty((16, 128), device="cuda", dtype=torch.bfloat16)
        depths = torch.zeros(16, dtype=torch.int64, device="cpu")
        w = torch.empty((256, 128), dtype=x.dtype, device="cpu")
        self.assertFalse(fused_vocab_head_projection_supported(x, w, 256))
        self.assertFalse(fused_trie_head_projection_supported(x, w.cuda(), depths, 256))
        self.assertFalse(fused_trie_head_projection_supported(x, w, depths.cuda(), 256))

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

    def test_deferred_trie_projection_replays_partial_tile(self):
        if torch.cuda.get_device_capability()[0] not in (9, 10, 12):
            self.skipTest("CuTe-DSL Stage-1 targets SM90, SM100, and SM120")

        # One-hot rows isolate the epilogue from GEMM rounding. A large logit
        # in the final 16-column tile must change normalization, but no SID.
        rows, hidden, vocab, c = 256, 1024, 8192 + 16, 256
        x = torch.eye(rows, hidden, dtype=torch.bfloat16, device="cuda")
        gen = torch.Generator(device=x.device).manual_seed(1219)
        weight = torch.randn(
            (vocab, hidden), dtype=x.dtype, device=x.device, generator=gen
        )
        idx = torch.arange(rows, device=x.device)
        depths = idx % 3

        def project():
            return fused_trie_head_project(
                x,
                weight,
                depths,
                vocab_size=vocab,
                token_start=TOKEN_START,
                codebook_size=c,
                defer_merge=True,
            )

        project()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sid, stats = project()
        self.assertEqual(stats.dtype, torch.int64)
        self.assertEqual(stats.shape, (rows, 65))
        for peak in (0, 20):
            weight[-1, :rows:2] = peak
            graph.replay()
            ref = weight[:, :rows].T.float()
            codes = ref[:, TOKEN_START : TOKEN_START + 3 * c].view(rows, 3, c)
            self.assertTrue(torch.equal(sid, codes[idx, depths]))
            norm = merge_tile_stats(stats, pack_tile_max=False)
            torch.testing.assert_close(
                norm.sum(1), torch.logsumexp(ref, dim=1), atol=5e-6, rtol=0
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


if __name__ == "__main__":
    unittest.main(verbosity=3)
