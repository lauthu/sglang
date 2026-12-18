# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity of SM120 cooperative vocabulary decode with staged CuTe."""

import unittest
from itertools import accumulate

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
            self.skipTest("Cooperative decode requires SM120")

    def _check(self, widths, stops, *, final=False, tied=False, subset=False):
        gen = torch.Generator(device="cuda").manual_seed(1218)
        w = sum(widths)
        leaders = len(widths)
        rows = w
        leader_rows = list(range(leaders))
        tail_starts = list(accumulate((v - 1 for v in widths), initial=0))[:-1]
        if subset:
            # One three-beam request in a different decode bucket is skipped.
            leader_rows[1:] = [i + 1 for i in leader_rows[1:]]
            tail_starts[1:] = [i + 2 for i in tail_starts[1:]]
            leaders += 1
            rows += 3
        logits = torch.randn(
            (rows, 151936), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        cum = -torch.rand(w, device="cuda", generator=gen)
        logits[:, 7] = 9
        logits[:, -1] = 8
        if tied:
            # Only the first group's cutoff forces extra radix passes.
            logits[0].zero_()
            logits[leaders : leaders + widths[0] - 1].zero_()
            cum[: widths[0]].zero_()
        elif len(stops[0]) == 1:
            cum[0] = -torch.inf
        tiles = logits.view(rows, 1187, 128).float()
        maxima = tiles.amax(-1)
        sums = (tiles - maxima.unsqueeze(-1)).exp().sum(-1)
        stats = torch.stack((maxima, sums), dim=-1).view(torch.int64).squeeze(-1)
        norm = merge_tile_stats(stats, pack_tile_max=True)
        table = torch.arange((w + 3) * 13, device="cuda", dtype=torch.int32).view(
            -1, 13
        )
        before, reference = table.clone(), table.clone()
        common = {
            "leader_logits": logits[:leaders],
            "tail_logits": logits[leaders:],
            "leader_rows": leader_rows,
            "tail_starts": tail_starts,
            "beam_widths": widths,
            "cum_logprobs": cum,
            "stop_token_ids": [
                torch.tensor(ids, dtype=torch.int64, device="cuda") for ids in stops
            ],
            "final": final,
            "kv_rows": torch.randperm(w, device="cuda", generator=gen) + 1,
            "kv_starts": [(i + 3) % 9 for i in range(len(widths))],
            "kv_len": 5,
        }
        expected = cutedsl_select_vocab_beams(
            **common,
            leader_normalizer=norm[:leaders],
            tail_normalizer=norm[leaders:],
            req_to_token=reference,
        )
        args = dict(
            **common,
            leader_tile_stats=stats[:leaders],
            tail_tile_stats=stats[leaders:],
            req_to_token=table,
        )
        self.assertIsNone(
            try_select_single_vocab(
                **{**args, "tail_tile_stats": stats[leaders:].clone()}
            )
        )
        self.assertIsNone(
            try_select_single_vocab(
                **{**args, "leader_rows": [*leader_rows[:-1], leaders]}
            )
        )
        if subset:
            # BeamGroup owns separate allocations. Check both admission and
            # graph replay without packing the inputs into a batch tensor.
            for key in ("cum_logprobs", "kv_rows"):
                args[key] = [piece.clone() for piece in args[key].split(widths)]
            malformed = args["cum_logprobs"].copy()
            malformed[-1] = malformed[-1][:-1]
            self.assertIsNone(
                try_select_single_vocab(**{**args, "cum_logprobs": malformed})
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
        self._check([256], [[7]])

    def test_no_survivors_pads_from_first_parent(self):
        self._check([37], [[7, 151935]])

    def test_ignored_eos_and_tie_order(self):
        self._check([64], [[]], tied=True)

    def test_final_step_ignores_stops_and_preserves_kv(self):
        self._check([256], [[7, 151935]], final=True)

    def test_mixed_widths_stop_sets_and_nonconsecutive_rows(self):
        self._check(
            [64, 37, 13],
            [[], [7, 151935], [7]],
            tied=True,
            subset=True,
        )

    def test_mixed_stops_first_warp_cutoff(self):
        # Under racecheck the first warp must not publish its survivor
        # cutoff while another warp is still reading the shared counts.
        self._check([8, 4], [[], [7, 151935]], tied=True, subset=True)

    def test_eight_independent_segments(self):
        self._check([32] * 8, [[]] * 8, tied=True)

    def test_batched_final_preserves_kv(self):
        self._check([43, 37], [[7], []], final=True, subset=True)


if __name__ == "__main__":
    unittest.main()
