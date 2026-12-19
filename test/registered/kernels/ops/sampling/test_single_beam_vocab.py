# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity of cooperative vocabulary selection with tensor and native top-k references."""

import unittest
from itertools import accumulate
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling import _single_beam_vocab
from sglang.kernels.ops.sampling._single_beam import supported_arch
from sglang.kernels.ops.sampling._single_beam_vocab import (
    prepare_native_decode,
    prepare_tiled_decode,
    prepare_vocab_prefill,
    try_select_single_vocab,
)
from sglang.srt.layers.logsumexp import row_logsumexp
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.beam_selection import reference_vocab
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSingleBeamVocab(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not supported_arch():
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")

    def _assert_equal(self, actual, expected):
        self.assertIsNotNone(actual)
        for name in type(expected).__struct_fields__:
            a, b = getattr(actual, name), getattr(expected, name)
            if isinstance(b, torch.Tensor):
                self.assertEqual(a.dtype, b.dtype, name)
                self.assertTrue(
                    torch.equal(a.view(torch.int32), b.view(torch.int32)), name
                )
            else:
                self.assertEqual(a, b, name)

    @staticmethod
    def _packed_stats(logits):
        rows, vocab = logits.shape
        tiles = (
            torch.nn.functional.pad(logits, (0, -vocab % 128), value=-torch.inf)
            .view(rows, -1, 128)
            .float()
        )
        maxima = tiles.amax(-1)
        sums = (tiles - maxima.unsqueeze(-1)).exp().sum(-1)
        sums.masked_fill_(maxima == -torch.inf, 0)
        return torch.stack((maxima, sums), dim=-1).view(torch.int64).squeeze(-1)

    def _check(
        self, widths, stops, *, final=False, tied=False, subset=False, vocab=151936
    ):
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
            (rows, vocab), device="cuda", dtype=torch.bfloat16, generator=gen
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
        stats = self._packed_stats(logits)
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
        expected = reference_vocab(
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
        # The first successful decode must work inside a graph immediately
        # after startup. A probe of the row reduction alone is insufficient.
        self.assertTrue(prepare_tiled_decode(logits.device, vocab))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = try_select_single_vocab(**args)
        self.assertIsNotNone(actual)
        for _ in range(2):
            table.copy_(before)
            graph.replay()
            self.assertTrue(torch.equal(table, reference))
            self._assert_equal(actual, expected)

    def _check_prefill(self, dtype, vocab, *, final=False):
        gen = torch.Generator(device="cuda").manual_seed(1218)
        logits = torch.randn((5, vocab), device="cuda", dtype=dtype, generator=gen)
        # A large prior makes distinct logits tie after normalization. Ranking
        # must still see the raw logits, including a winner in the last tile.
        logits[1, -1] = 9
        logits[1, 7] = 8
        logits[2].zero_()
        logits[4].fill_(-torch.inf)
        cum = torch.tensor([-(2.0**30), -0.1, -0.2, -0.5], device="cuda")
        common = dict(
            leader_logits=logits,
            leader_rows=[1, 2, 4, 0],
            beam_widths=[256, 37, 13, 512],
            first_step=True,
            final=final,
            stop_token_ids=[
                torch.tensor(ids, device="cuda", dtype=torch.int64)
                for ids in ([7, vocab - 1], [], [0, 1], [7])
            ],
        )
        self.assertEqual(cum.numel(), len(common["beam_widths"]))
        expected = reference_vocab(**common, cum_logprobs=cum)
        args = dict(
            **common,
            cum_logprobs=[piece.clone() for piece in cum.split(1)],
        )
        # Preparation must warm the selector itself as well as the probe.
        self.assertTrue(
            prepare_vocab_prefill(logits.device, dtype, vocab, row_logsumexp)
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = try_select_single_vocab(**args)
        self.assertIsNotNone(actual)
        graph.replay()
        self._assert_equal(actual, expected)
        self._assert_equal(try_select_single_vocab(**args), expected)

    def test_prefill_from_logits(self):
        device = torch.device("cuda")
        self.assertTrue(
            prepare_vocab_prefill(device, torch.float32, 16384, row_logsumexp)
        )
        self.assertFalse(
            prepare_vocab_prefill(
                torch.device("cpu"), torch.float32, 16384, row_logsumexp
            )
        )
        self.assertFalse(
            prepare_vocab_prefill(device, torch.int32, 16384, row_logsumexp)
        )
        # The installed reference uses a different reduction for smaller widths.
        self.assertFalse(
            prepare_vocab_prefill(device, torch.float32, 8192, row_logsumexp)
        )
        self._check_prefill(torch.float32, 151936)
        self._check_prefill(torch.bfloat16, 32000)
        self._check_prefill(torch.float16, 32769, final=True)

    def test_prefill_fallback(self):
        args = dict(
            leader_logits=torch.zeros((1, 512), device="cuda"),
            leader_rows=[0],
            beam_widths=[257],
            cum_logprobs=torch.zeros(1, device="cuda"),
            first_step=True,
            stop_token_ids=[torch.tensor([1], device="cuda")],
        )
        self.assertIsNone(try_select_single_vocab(**args))
        args["beam_widths"] = [256]
        self.assertIsNone(try_select_single_vocab(**args))
        backing = torch.zeros(16385, device="cuda")
        self.assertTrue(
            prepare_vocab_prefill(backing.device, backing.dtype, 16384, row_logsumexp)
        )
        # A contiguous view can still start in the middle of a vector.
        args["leader_logits"] = backing[1:].view(1, -1)
        self.assertIsNone(try_select_single_vocab(**args))
        args["leader_logits"] = backing[:-1].view(1, -1)
        self.assertIsNotNone(try_select_single_vocab(**args))
        self.assertIsNone(try_select_single_vocab(**args, kv_len=1))
        stats = self._packed_stats(args["leader_logits"])
        self.assertIsNone(try_select_single_vocab(**args, leader_tile_stats=stats))

    def test_oom_only_retries_before_launch(self):
        from sglang.srt.beam_search.mega_selection import launch_mega_segments

        logits = torch.arange(32768, device="cuda", dtype=torch.float32).view(2, 16384)
        self.assertTrue(
            prepare_vocab_prefill(
                logits.device, logits.dtype, logits.size(1), row_logsumexp
            )
        )
        logits[1].neg_()
        priors = torch.zeros(2, device="cuda")
        attempts = []

        def run(entries):
            return try_select_single_vocab(
                leader_logits=logits,
                leader_rows=entries,
                beam_widths=[4] * len(entries),
                cum_logprobs=priors[: len(entries)],
                first_step=True,
            )

        def select(step, entries):
            attempts.append(entries)
            if len(entries) == 2:
                with patch.object(
                    torch.Tensor, "new_empty", side_effect=torch.cuda.OutOfMemoryError()
                ):
                    return run(entries)
            return run(entries)

        expected = run([0, 1])
        self.assertIsNotNone(expected)
        parts = list(launch_mega_segments({0: [0, 1]}, select))
        self.assertEqual(attempts, [[0, 1], [0], [1]])
        self.assertEqual(len(parts), 2)
        for name in ("tokens", "parent_idx", "cum_logprobs"):
            result = torch.cat([getattr(out, name) for _, _, out in parts])
            self.assertTrue(torch.equal(result, getattr(expected, name)), name)

        with patch.object(_single_beam_vocab, "_module") as factory:
            factory.return_value.select.side_effect = torch.cuda.OutOfMemoryError()
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                run([0, 1])

    def _check_native(
        self, dtype, vocab, *, tied=False, final=False, masked=False, padded=False
    ):
        from sglang.srt.beam_search.coordinator import _rows_topk_logprobs
        from sglang.srt.beam_search.joint_select import joint_select, select_final_topk

        width = 64
        device = torch.device("cuda", torch.cuda.current_device())
        self.assertTrue(prepare_native_decode(device, dtype, vocab, row_logsumexp))
        gen = torch.Generator(device=device).manual_seed(832)
        logits = torch.randn((width, vocab), generator=gen, device=device, dtype=dtype)
        prior = -torch.rand(width, generator=gen, device=device)
        if padded:
            # A padded ParallelLMHead is sliced to the logical vocabulary
            # before beam selection. Neither inference pass may read padding.
            # End the backing allocation at the last valid column. A
            # vector load past the tail is also visible to memcheck.
            pitch = vocab + (-vocab % 64)
            backing = logits.new_full(((width - 1) * pitch + vocab,), torch.inf)
            logits = backing.as_strided((width, vocab), (pitch, 1)).copy_(logits)
            self.assertFalse(logits.is_contiguous())
            logits[-1, -1] = 16
        if tied:
            # Overfill both radix winner buffers. These distinct logits round
            # to equal normalized scores. The original row top-k still puts
            # the high-index columns first, ahead of lower-valued columns.
            logits.zero_()
            logits[:, -width // 2 :] = 2.0**-26
            prior.zero_()
        if masked:
            logits[0].fill_(-torch.inf)
        stops = torch.tensor([0, vocab - 1], device=device)
        lp, ids = _rows_topk_logprobs(
            (logits[:1], logits[1:]), 2 * width, use_row_logsumexp_kernel=True
        )
        kwargs = dict(
            leader_logits=logits[:1],
            tail_logits=logits[1:],
            leader_rows=[0],
            tail_starts=[0],
            beam_widths=[width],
            cum_logprobs=prior,
            native_decode=True,
            final=final,
            stop_token_ids=None if final else [stops],
        )
        got = try_select_single_vocab(**kwargs)
        self.assertIsNotNone(got)
        if final:
            ref = select_final_topk(prior, lp, ids, width)
            before = (ref.tokens, ref.parent_idx, ref.cum_logprobs)
        else:
            ref = joint_select(prior, lp, ids, stops, width)
            before = (ref.next_tokens, ref.parent_idx, ref.new_cum_logprobs)
            for field in (
                "fin_tokens",
                "fin_parent_idx",
                "fin_cum_logprobs",
                "num_survivors",
                "num_finished",
            ):
                a, b = getattr(got, field), getattr(ref, field)
                self.assertTrue(
                    torch.equal(
                        a.reshape(-1).view(torch.int32), b.reshape(-1).view(torch.int32)
                    ),
                    field,
                )
        for a, b in zip(
            (got.tokens, got.parent_idx, got.cum_logprobs), before, strict=True
        ):
            self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
        self.assertIsNone(try_select_single_vocab(**dict(kwargs, beam_widths=[32])))
        self.assertIsNone(
            try_select_single_vocab(**dict(kwargs, tail_logits=logits[1:].clone()))
        )
        self.assertIsNone(
            try_select_single_vocab(**dict(kwargs, leader_tile_stats=logits))
        )
        if padded and vocab % 16 == 0:
            # A row pitch that misaligns the second vector load is unsafe
            # even when the first data pointer and logical width are aligned.
            bad = torch.nn.functional.pad(logits, (0, 1))[:, :vocab]
            self.assertIsNone(
                try_select_single_vocab(
                    **dict(kwargs, leader_logits=bad[:1], tail_logits=bad[1:])
                )
            )

    def test_native_probe_rejects_invalid_reference(self):
        device = torch.device("cuda", torch.cuda.current_device())

        def half_precision(rows):
            return rows[:, 0], rows[:, 1]

        with patch.object(_single_beam_vocab, "_module") as factory:
            self.assertFalse(
                prepare_native_decode(device, torch.bfloat16, 32000, half_precision)
            )
            factory.return_value.probe_norm.assert_not_called()

    def test_native_decode_projection_and_ties(self):
        for dtype, vocab in ((torch.bfloat16, 32000), (torch.float32, 32001)):
            self._check_native(dtype, vocab)
            self._check_native(dtype, vocab, masked=True, final=True)
            self._check_native(dtype, vocab, tied=True, final=True)
            self._check_native(dtype, vocab, tied=True)

    def test_native_padded_projection(self):
        # The BF16 shape has V % 16 != 0 despite vector-aligned rows.
        self._check_native(torch.bfloat16, 32008, padded=True)
        self._check_native(torch.bfloat16, 16385, padded=True)
        self._check_native(torch.float32, 32016, padded=True, final=True)

    def test_native_mixed_width_graph_and_kv(self):
        from sglang.srt.beam_search.coordinator import _rows_topk_logprobs
        from sglang.srt.beam_search.joint_select import joint_select

        device = torch.device("cuda", torch.cuda.current_device())
        dtype, vocab, widths = torch.float32, 32001, [33, 64]
        self.assertTrue(prepare_native_decode(device, dtype, vocab, row_logsumexp))
        n = sum(widths)
        gen = torch.Generator(device=device).manual_seed(99)
        x = torch.randn((n, vocab), generator=gen, dtype=dtype, device=device)
        x = torch.nn.functional.pad(x, (0, -vocab % 64), value=torch.inf)[:, :vocab]
        # Only the first segment overflows the radix histogram. The second
        # finishes one EOS while the first is still refining its cutoff.
        x[0].zero_()
        x[2:34].zero_()
        x[1, 7] = 16
        prior = torch.zeros(n, device=device)
        stops = [
            torch.empty(0, dtype=torch.long, device=device),
            torch.tensor([7], device=device),
        ]
        rows = torch.arange(n, device=device)
        initial = torch.arange(n * 4, device=device, dtype=torch.int32).view(n, 4)
        table = initial.clone()
        args = dict(
            leader_logits=x[:2],
            tail_logits=x[2:],
            leader_rows=[0, 1],
            tail_starts=[0, 32],
            beam_widths=widths,
            cum_logprobs=prior,
            native_decode=True,
            stop_token_ids=stops,
            req_to_token=table,
            kv_rows=rows,
            kv_starts=[1, 1],
            kv_len=1,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = try_select_single_vocab(**args)
        self.assertIsNotNone(got)
        for _ in range(2):
            table.copy_(initial)
            graph.replay()
            for i, w in enumerate(widths):
                j = sum(widths[:i])
                beams = slice(j, j + w)
                tail = args["tail_starts"][i] + 2
                lp, ids = _rows_topk_logprobs(
                    (x[i : i + 1], x[tail : tail + w - 1]),
                    2 * w,
                    use_row_logsumexp_kernel=True,
                )
                ref = joint_select(prior[beams], lp, ids, stops[i], w)
                self.assertTrue(torch.equal(got.tokens[beams], ref.next_tokens))
                self.assertTrue(torch.equal(got.parent_idx[beams], ref.parent_idx))
                self.assertTrue(
                    torch.equal(
                        got.cum_logprobs[beams].view(torch.int32),
                        ref.new_cum_logprobs.view(torch.int32),
                    )
                )
                self.assertTrue(torch.equal(got.num_finished[i], ref.num_finished))
                self.assertTrue(
                    torch.equal(got.fin_tokens[2 * j : 2 * (j + w)], ref.fin_tokens)
                )
                expected = initial[beams, 1][ref.parent_idx]
                self.assertTrue(torch.equal(got.old_kv[beams, 0], initial[beams, 1]))
                self.assertTrue(torch.equal(got.new_kv[beams, 0], expected))
                self.assertTrue(torch.equal(table[beams, 1], expected))

    def test_tiled_cutoff_keeps_local_logit_order(self):
        # A single parent owns the best 2W candidates. Distinct BF16 logits
        # collapse to the same FP32 score when subtracting the row max, so a
        # cutoff based only on flat IDs would introduce excluded low tokens.
        width, vocab = 64, 32000
        prior = torch.full((width,), -100.0, device="cuda")
        prior[0] = 0
        self.assertTrue(prepare_tiled_decode(prior.device, vocab))
        for spacing, count in ((1, 129), (128, 129), (1, 4096)):
            # Exercise ties within a tile and across more tiles than winners.
            logits = torch.full(
                (width, vocab), -50, dtype=torch.bfloat16, device="cuda"
            )
            # Overfill the 2048-entry radix winner buffer in the third
            # case. All raw logits near the top remain distinct.
            cols = torch.arange(count, device="cuda")
            logits[0, cols * spacing] = ((cols - count) * (2.0**-34)).bfloat16()
            logits[0, -1] = 10
            stats = self._packed_stats(logits)
            got = try_select_single_vocab(
                leader_logits=logits[:1],
                tail_logits=logits[1:],
                leader_tile_stats=stats[:1],
                tail_tile_stats=stats[1:],
                leader_rows=[0],
                tail_starts=[0],
                beam_widths=[width],
                cum_logprobs=prior,
                final=True,
            )
            self.assertIsNotNone(got)
            raw = torch.topk(logits[0], 2 * width)
            norm = merge_tile_stats(stats, pack_tile_max=True)
            scores = (raw.values[:width].float() - norm[0, 0]) - norm[0, 1]
            self.assertTrue(torch.equal(got.tokens, raw.indices[:width]))
            self.assertTrue(torch.equal(got.parent_idx, torch.zeros_like(got.tokens)))
            self.assertTrue(
                torch.equal(
                    got.cum_logprobs.view(torch.int32), scores.view(torch.int32)
                )
            )

    def test_dynamic_vocabulary(self):
        # EOS expands 2W tiles. At T=250 the token keys outgrow the tile keys.
        self._check([32, 17], [[7, 31999], []], vocab=32000, subset=True)
        # Non-padded flat indices and bounds on the last tile.
        self._check([37], [[7, 32768]], vocab=32769)
        self._check([13, 9], [[], [7, 256]], vocab=257, tied=True)
        self._check([8], [[7]], vocab=127)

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
