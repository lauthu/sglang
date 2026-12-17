# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity of SM120 cooperative vocabulary decode with staged CuTe."""

import unittest

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling._single_beam_vocab import try_select_single_vocab
from sglang.kernels.ops.sampling.mega_vocab_select import cutedsl_select_vocab_beams
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSingleBeamVocab(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not current_arch().is_sm(12, 0):
            self.skipTest("Single-group cooperative decode requires SM120")

    def _check(self, w, stops, *, final=False, tied=False):
        gen = torch.Generator(device="cuda").manual_seed(1218)
        logits = torch.randn(
            (w, 151936), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        cum = -torch.rand(w, device="cuda", generator=gen)
        if tied:
            # More than 2048 equal tile and token candidates force tie refinement.
            logits.zero_()
            cum.zero_()
        else:
            logits[:, 7] = 9
            logits[:, -1] = 8
            if len(stops) == 1:
                cum[0] = -torch.inf
        tiles = logits.view(w, 1187, 128).float()
        maxima = tiles.amax(-1)
        sums = (tiles - maxima.unsqueeze(-1)).exp().sum(-1)
        stats = torch.stack((maxima, sums), dim=-1).view(torch.int64).squeeze(-1)
        norm = merge_tile_stats(stats, pack_tile_max=True)
        table = torch.arange((w + 3) * 13, device="cuda", dtype=torch.int32).view(
            -1, 13
        )
        before, reference = table.clone(), table.clone()
        common = {
            "leader_logits": logits[:1],
            "tail_logits": logits[1:],
            "leader_rows": [0],
            "tail_starts": [0],
            "beam_widths": [w],
            "cum_logprobs": cum,
            "stop_token_ids": [torch.tensor(stops, dtype=torch.int64, device="cuda")],
            "final": final,
            "kv_rows": torch.randperm(w, device="cuda", generator=gen) + 1,
            "kv_starts": [3],
            "kv_len": 5,
        }
        expected = cutedsl_select_vocab_beams(
            **common,
            leader_normalizer=norm[:1],
            tail_normalizer=norm[1:],
            req_to_token=reference,
        )
        args = dict(
            **common,
            leader_tile_stats=stats[:1],
            tail_tile_stats=stats[1:],
            req_to_token=table,
        )
        self.assertIsNone(
            try_select_single_vocab(**{**args, "tail_tile_stats": stats[1:].clone()})
        )
        self.assertTrue(torch.equal(table, before))
        self.assertIsNotNone(try_select_single_vocab(**args))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = try_select_single_vocab(**args)
        self.assertIsNotNone(actual)
        for _ in range(2):
            table.copy_(before)
            graph.replay()
            self.assertTrue(torch.equal(table, reference))
            for name in type(expected).__struct_fields__:
                a, b = getattr(actual, name), getattr(expected, name)
                if isinstance(b, torch.Tensor):
                    self.assertEqual(a.dtype, b.dtype, name)
                    self.assertTrue(
                        torch.equal(a.view(torch.int32), b.view(torch.int32)), name
                    )
                else:
                    self.assertEqual(a, b, name)

    def test_eos_crosses_warp_and_cta_boundaries(self):
        # W-1 stop tokens precede the W-th survivor in the second 256 ranks.
        self._check(256, [7])

    def test_no_survivors_pads_from_first_parent(self):
        self._check(37, [7, 151935])

    def test_ignored_eos_and_tie_order(self):
        self._check(64, [], tied=True)

    def test_final_step_ignores_stops_and_preserves_kv(self):
        self._check(256, [7, 151935], final=True)


if __name__ == "__main__":
    unittest.main()
