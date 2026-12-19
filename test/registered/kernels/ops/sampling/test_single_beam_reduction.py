# SPDX-License-Identifier: Apache-2.0
"""Check row normalization and cooperative radix reduction across requests."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling import _single_beam as beam
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSingleBeamReduction(CustomTestCase):
    def test_incompatible_cute_kernel_fails_before_launch(self):
        from sglang.kernels.ops.sampling import _cute_beam as impl

        device = torch.device("cuda", torch.cuda.current_device())
        with (
            patch.object(impl, "_check_grid_workspace") as workspace,
            patch.object(impl.cute, "compile") as compile_mock,
            patch.object(impl.driver, "cuLaunchCooperativeKernel") as launch,
        ):
            workspace.return_value = False
            self.assertIsNone(impl.compile_beam(object(), 2, device))
            compile_mock.assert_not_called()
            workspace.return_value = True
            executor = compile_mock.return_value.to.return_value
            executor.jit_module.cuda_library = []
            self.assertIsNone(impl.compile_beam(object(), 2, device))
            executor.jit_module.cuda_library = [1]
            ok = impl.driver.CUresult.CUDA_SUCCESS
            with (
                patch.object(
                    impl.driver, "cuLibraryGetKernelCount", return_value=(ok, 1)
                ),
                patch.object(
                    impl.driver, "cuLibraryEnumerateKernels", return_value=(ok, [1])
                ),
                patch.object(impl.driver, "cuKernelGetFunction", return_value=(ok, 1)),
                patch.object(
                    impl.driver,
                    "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                    return_value=(ok, 1),
                ),
                patch.object(
                    impl.driver, "cuFuncGetParamInfo", return_value=(ok, 4, 8)
                ),
            ):
                self.assertIsNone(impl.compile_beam(object(), 2, device))
            launch.assert_not_called()

    def test_calibration_cache(self):
        device = torch.device("cuda", 0)
        with (
            patch.object(beam, "_MODES", {}),
            patch.object(beam, "supported_arch", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing") as capturing,
            patch.object(
                beam, "_calibrate", side_effect=[0, 1, None, 9, RuntimeError("probe")]
            ) as probe,
        ):
            capturing.return_value = True
            self.assertIsNone(beam.get_reduction_mode(device, False, 256))
            probe.assert_not_called()
            capturing.return_value = False
            self.assertEqual(beam.get_reduction_mode(device, False, 256), 0)
            self.assertEqual(beam.get_reduction_mode(device, True, 256), 1)
            self.assertIsNone(beam.get_reduction_mode(device, True, 257))
            self.assertIsNone(beam.get_reduction_mode(device, True, 257))
            other = torch.device("cuda", 1)
            self.assertEqual(beam.get_reduction_mode(other, True, 256), 9)
            self.assertIsNone(beam.get_reduction_mode(other, False, 256))
            self.assertIsNone(beam.get_reduction_mode(other, False, 256))
            capturing.return_value = True
            self.assertEqual(beam.get_reduction_mode(device, True, 256), 1)
            self.assertEqual(probe.call_count, 5)

    def test_cold_capture_does_not_cache_a_decline(self):
        if not torch.cuda.is_available() or not beam.supported_arch():
            self.skipTest("Cooperative beam selection requires SM90, SM100 or SM120")
        from sglang.kernels.ops.sampling import _cute_beam, _single_beam_trie

        device = torch.device("cuda", torch.cuda.current_device())
        with (
            patch.object(_single_beam_trie, "_DECODE_KERNELS", {}),
            patch.object(_cute_beam, "compile_beam") as compile_beam,
            patch.object(torch.cuda, "is_current_stream_capturing") as capturing,
        ):
            capturing.return_value = True
            self.assertIsNone(_single_beam_trie._trie_module(device, True, False))
            compile_beam.assert_not_called()
            capturing.return_value = False
            actual = _single_beam_trie._trie_module(device, True, False)
            self.assertIs(actual, compile_beam.return_value)
            capturing.return_value = True
            self.assertIs(_single_beam_trie._trie_module(device, True, False), actual)
            compile_beam.assert_called_once()

    def test_bitwise_at_reduction_boundaries(self):
        if not torch.cuda.is_available() or not beam.supported_arch():
            self.skipTest("Cooperative beam selection requires SM90, SM100 or SM120")
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device).manual_seed(2026)
        for n in (1, 2, 32, 33, 256, 257, 1002, 1187):
            pairs = torch.rand((128, n, 2), device=device, generator=gen)
            pairs[..., 0] = (pairs[..., 0] * 10 - 5).bfloat16().float()
            pairs[..., 1].mul_(127).add_(1)
            pairs[::2, ::2, 0] = -torch.inf
            pairs[::2, ::2, 1] = 0
            stats = pairs.view(torch.int64).squeeze(-1)
            out = pairs.new_empty((27, len(stats), 2))
            for pack in (False, True):
                with self.subTest(tiles=n, pack=pack):
                    mode = beam.get_reduction_mode(device, pack, n)
                    self.assertIsNotNone(mode)
                    beam._probe_module().probe(stats, out)
                    ref = merge_tile_stats(stats, pack_tile_max=pack)
                    self.assertTrue(
                        torch.equal(
                            out[mode].view(torch.int32), ref[:, :2].view(torch.int32)
                        )
                    )

    def test_replay_swaps_radix_depth(self):
        if not torch.cuda.is_available() or not beam.supported_arch():
            self.skipTest("Cooperative beam selection requires SM90, SM100 or SM120")
        from sglang.kernels.ops.sampling._single_beam_vocab import (
            prepare_native_decode,
            try_select_single_vocab,
        )
        from sglang.srt.beam_search.coordinator import _rows_topk_logprobs
        from sglang.srt.beam_search.joint_select import select_final_topk
        from sglang.srt.layers.logsumexp import row_logsumexp

        device = torch.device("cuda", torch.cuda.current_device())
        w, vocab = 64, 32001
        self.assertTrue(
            prepare_native_decode(device, torch.float32, vocab, row_logsumexp)
        )
        x = torch.zeros((2 * w, vocab), device=device)
        prior = torch.zeros(2 * w, device=device)
        args = dict(
            leader_logits=x[:2],
            tail_logits=x[2:],
            leader_rows=[0, 1],
            tail_starts=[0, w - 1],
            beam_widths=[w, w],
            cum_logprobs=prior,
            native_decode=True,
            final=True,
        )
        self.assertIsNotNone(try_select_single_vocab(**args))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = try_select_single_vocab(**args)
        # Alternate the request that recycles histogram slots. Its distinct
        # raw logits round to a single score and require an index tie-break.
        # The other request has signed scores on both sides of zero.
        ramp = torch.linspace(0.25, 0.5, w, device=device)
        for deep in (0, 1, 0, 1):
            x[:2].zero_()
            x[deep, -w // 2 :] = 2.0**-26
            x[1 - deep, -w:] = ramp
            prior.zero_()
            prior[(1 - deep) * w] = 10.0
            graph.replay()
            for i in range(2):
                rows = slice(i * w, (i + 1) * w)
                tail = 2 + i * (w - 1)
                lp, ids = _rows_topk_logprobs(
                    (x[i : i + 1], x[tail : tail + w - 1]),
                    2 * w,
                    use_row_logsumexp_kernel=True,
                )
                ref = select_final_topk(prior[rows], lp, ids, w)
                for name in ("tokens", "parent_idx", "cum_logprobs"):
                    actual = getattr(got, name)[rows].view(torch.int32)
                    self.assertTrue(
                        torch.equal(actual, getattr(ref, name).view(torch.int32)), name
                    )


if __name__ == "__main__":
    unittest.main()
