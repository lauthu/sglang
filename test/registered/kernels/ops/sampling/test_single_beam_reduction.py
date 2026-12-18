# SPDX-License-Identifier: Apache-2.0
"""Check row normalization independently of selection and ranking."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling import _single_beam as beam
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSingleBeamReduction(CustomTestCase):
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


if __name__ == "__main__":
    unittest.main()
