# SPDX-License-Identifier: Apache-2.0
"""Check the shared FP32 row reduction against an independent FP64 sum."""

import unittest

import torch

from sglang.kernels.ops.gemm.beam.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling.beam.common import supported_arch
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestMegaBeamReduction(CustomTestCase):
    def test_merge_tile_stats(self):
        if not torch.cuda.is_available() or not supported_arch():
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")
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
                plain = merge_tile_stats(stats, pack_tile_max=False)
                packed = merge_tile_stats(stats, pack_tile_max=True)
                self.assertTrue(torch.equal(plain, packed[:, :2]))
                self.assertTrue(torch.equal(peak, packed[:, 2:]))
                self.assertTrue(torch.equal(plain[:, 0], peak.amax(1)))
                self.assertEqual(plain[0, 1].item(), 0)
                ref = torch.logsumexp(peak.double() + mass.double().log(), dim=1)
                torch.testing.assert_close(plain.sum(1), ref.float(), atol=5e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
