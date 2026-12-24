# SPDX-License-Identifier: Apache-2.0
"""Check the shared FP32 row reduction against an independent FP64 sum."""

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.gemm.beam.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling.beam.common import supported_arch
from sglang.kernels.ops.sampling.beam.mega import jit
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestMegaBeamReduction(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available() or not supported_arch():
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")

    def test_merge_tile_stats(self):
        device = torch.device("cuda", torch.cuda.current_device())
        self.assertIsNot(jit.prepare_tile_merge(device), jit._torch_merge)
        gen = torch.Generator(device="cuda").manual_seed(2026)
        for tiles in (1, 2, 32, 33, 256, 257, 1002, 1187, 1378):
            with self.subTest(tiles=tiles):
                pairs = torch.rand((128, tiles, 2), device="cuda", generator=gen)
                peak, mass = pairs.unbind(-1)
                peak.mul_(10).sub_(5)
                mass.mul_(127).add_(1)
                # All masked, one live tile, or equal peaks across the row.
                peak[:3], mass[:3] = -torch.inf, 0
                peak[1:3, -1], mass[1:3, -1] = 7, 1
                peak[2, 0] = 7
                mass[2, 0] += 1
                stats = pairs.view(torch.int64).squeeze(-1)
                norm = merge_tile_stats(stats)
                self.assertEqual(norm.shape, (len(stats), 2))
                self.assertEqual(norm.dtype, torch.float32)
                self.assertEqual(norm.device, stats.device)
                self.assertTrue(torch.equal(norm[:, 0], peak.amax(1)))
                self.assertEqual(norm[0, 1].item(), 0)
                ref = torch.logsumexp(peak.double() + mass.double().log(), dim=1)
                torch.testing.assert_close(norm.sum(1), ref.float(), atol=5e-6, rtol=0)

    def test_cold_capture_and_unavailable_merge(self):
        # Cross the fallback's chunk boundary and preserve a log mass too
        # small to survive addition to the absolute row peak in FP32.
        gen = torch.Generator(device="cuda").manual_seed(2026)
        pairs = torch.rand((1025, 1025, 2), device="cuda", generator=gen)
        peak, mass = pairs.unbind(-1)
        peak.mul_(30).sub_(15)
        mass.mul_(127).add_(1)
        peak[0], mass[0] = -torch.inf, 0
        peak[-1].fill_(2**25)
        stats = pairs.view(torch.int64).squeeze(-1)

        def check(norm):
            maximum = peak.amax(1)
            shifted = peak.double() - maximum[:, None]
            ref = torch.logsumexp(shifted + mass.double().log(), dim=1)
            ref[0] = 0
            self.assertTrue(torch.equal(norm[:, 0], maximum))
            torch.testing.assert_close(norm[:, 1], ref.float(), atol=5e-6, rtol=0)

        with (
            patch.object(jit, "_tile_merges", {}),
            patch.object(jit, "_jit_merge", jit.cache_once(jit._jit_merge.__wrapped__)),
            patch.object(jit, "load_jit", side_effect=RuntimeError("no nvcc")) as build,
        ):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                norm = merge_tile_stats(stats)
            build.assert_not_called()
            graph.replay()
            check(norm)
            peak[1, -1] = 80
            graph.replay()
            check(norm)
            # Cold capture must not poison a later eager preparation.
            jit.prepare_tile_merge(stats.device)
            build.assert_called_once()
            check(merge_tile_stats(stats))
            build.assert_called_once()

    def test_merge_launch_error_propagates(self):
        stats = torch.zeros((2, 1), dtype=torch.int64, device="cuda")
        launch = Mock(side_effect=RuntimeError("merge launch failed"))
        with patch.object(jit, "_tile_merges", {stats.device: launch}):
            with self.assertRaisesRegex(RuntimeError, "merge launch failed"):
                merge_tile_stats(stats)
        launch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
