# SPDX-License-Identifier: Apache-2.0
"""Bitwise comparisons of single-launch decode with staged CuTe selection."""

import unittest

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling._single_beam_trie import (
    build_single_trie_metadata,
    try_select_single_trie,
)
from sglang.kernels.ops.sampling.mega_beam_select import cutedsl_select_trie_beams
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSingleBeamTrie(CustomTestCase):
    def setUp(self):
        if not current_arch().is_sm(12, 0):
            self.skipTest("Cooperative decode requires SM120")

    def _check(self, depth, widths, c, *, sparse=False, subset=False):
        # A different depth may occupy four rows between the first two
        # requests. K1 retains that request, the decode bucket excludes it.
        w = sum(widths)
        physical = w + (4 if subset else 0)
        leaders = len(widths) + int(subset)
        leader_rows = []
        tail_starts = []
        tail = 0
        for i, width in enumerate(widths):
            leader_rows.append(i + int(subset and i > 0))
            tail_starts.append(tail)
            tail += width - 1
            if subset and i == 0:
                tail += 3
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device).manual_seed(72)
        final = depth == 2
        mask, csr = None, None
        if sparse:
            # AB=32 is absent. The last child of AB=31 and the first
            # child of AB=33 match, and duplicates leave holes in both.
            csr = (
                torch.tensor([0, 31, 33, c * c - 1], device=device, dtype=torch.int32),
                torch.tensor([0, 0, 6, 10, 11], device=device, dtype=torch.int32),
                torch.tensor(
                    [2, 2, 7, 7, 7, 91, 91, 91, 122, 125, 3],
                    device=device,
                    dtype=torch.int16,
                ),
                6,
            )
            ab = torch.tensor([31, 33, 32, 0, c * c - 1], device=device).repeat(
                (w + 4) // 5
            )[:w]
            prefix = torch.stack((ab // c, ab % c), dim=1)
        else:
            prefix = torch.randint(c, (w, depth), device=device, generator=gen)
            mask = torch.zeros((c**depth, c), dtype=torch.bool, device=device)
            mask[1:, 1:64:3] = True
            mask[2::2, 100:111] = True
            prefix[0].fill_(1)
        meta = build_single_trie_metadata(
            codebook_size=c, child_masks=mask, sparse_csr=csr
        )
        self.assertIsNotNone(meta)
        z = torch.randn((physical, c), device=device, generator=gen)
        prior = torch.randn(w, device=device, generator=gen)
        pairs = torch.rand((physical, 1187, 2), device=device, generator=gen)
        pairs[..., 1].mul_(127).add_(1)
        stats = pairs.view(torch.int64).squeeze(-1)
        table = torch.arange((w + 3) * 8, device=device, dtype=torch.int32).view(-1, 8)
        ref_table = table.clone()
        rows = torch.randperm(w, device=device, generator=gen) + 1
        args = {
            "leader_logits": z[:leaders],
            "tail_logits": z[leaders:],
            "leader_rows": leader_rows,
            "tail_starts": tail_starts,
            "beam_widths": widths,
            "prefix_codes": prefix,
            "cum_logprobs": prior,
            "depth": depth,
            "final": final,
            "codebook_size": c,
            "token_start": 32000,
            "child_masks": mask,
            "sparse_csr": csr,
            "kv_rows": None if final else rows,
            "kv_starts": None if final else list(range(len(widths))),
            "kv_len": 0 if final else 1,
        }
        candidate = dict(
            args,
            metadata=meta,
            leader_tile_stats=stats[:leaders],
            tail_tile_stats=stats[leaders:],
            req_to_token=None if final else table,
        )

        def compare(out):
            self.assertIsNotNone(out)
            norm = merge_tile_stats(stats, pack_tile_max=False)
            ref = cutedsl_select_trie_beams(
                **args,
                leader_normalizer=norm[:leaders],
                tail_normalizer=norm[leaders:],
                req_to_token=None if final else ref_table,
            )
            self.assertEqual(out.offsets, ref.offsets)
            self.assertEqual(out.row_offsets, ref.row_offsets)
            for name in (
                "tokens",
                "parent_idx",
                "cum_logprobs",
                "prefix_codes",
                "old_kv",
                "new_kv",
            ):
                actual, expected = getattr(out, name), getattr(ref, name)
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    self.assertTrue(
                        torch.equal(
                            actual.view(torch.uint8), expected.view(torch.uint8)
                        ),
                        name,
                    )
            self.assertTrue(torch.equal(table, ref_table))

        # Non-adjacent K1 views must fall back before modifying KV.
        self.assertIsNone(
            try_select_single_trie(**dict(candidate, tail_logits=z[leaders:].clone()))
        )
        if len(widths) > 1:
            # Reject an out-of-range member of an otherwise valid bucket
            # before any group has written back its KV remap.
            invalid = [*tail_starts[:-1], physical]
            self.assertIsNone(
                try_select_single_trie(**dict(candidate, tail_starts=invalid))
            )
        self.assertTrue(torch.equal(table, ref_table))
        compare(try_select_single_trie(**candidate))
        if len(widths) > 1:
            # Each request owns its frontier in the scheduler. Separate backing
            # allocations and a nonzero offset expose assumptions of contiguity.
            def pieces(flat):
                parts = []
                for piece in flat.split(widths):
                    storage = piece.new_zeros((len(piece) + 3, *piece.shape[1:]))
                    parts.append(storage[3:].copy_(piece))
                return parts

            candidate.update(
                prefix_codes=pieces(prefix),
                cum_logprobs=pieces(prior),
                kv_rows=None if final else pieces(rows),
            )
            invalid = candidate["prefix_codes"].copy()
            invalid[-1] = invalid[-1][1:]
            self.assertIsNone(
                try_select_single_trie(**dict(candidate, prefix_codes=invalid))
            )
            self.assertTrue(torch.equal(table, ref_table))
            compare(try_select_single_trie(**candidate))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = try_select_single_trie(**candidate)

        def replay():
            if len(widths) > 1:
                for dst, src in zip(
                    candidate["cum_logprobs"], prior.split(widths), strict=True
                ):
                    dst.copy_(src)
            graph.replay()
            compare(out)

        if len(widths) > 1:
            # Only the first group needs to refine tied scores into the
            # physical index. Independent barriers must tolerate extra passes.
            prior[: widths[0]].zero_()
            for rs in (slice(0, 1), slice(leaders, leaders + widths[0] - 1)):
                pairs[rs].zero_()
                pairs[rs, :, 1].fill_(1)
                z[rs].zero_()
            replay()
        # Exact score ties exceed shared memory, forcing radix refinement
        # into the inverted physical ID. Reuse the graph after changing data.
        pairs.zero_()
        pairs[..., 1].fill_(1)
        z.zero_()
        prior.zero_()
        replay()
        # Verify fallback when all parents are dead and when legal children
        # are model-masked. These give distinct results for CSR and dense.
        z[:, 7] = -torch.inf
        prior.fill_(-torch.inf)
        replay()
        prior.zero_()
        z.fill_(-torch.inf)
        replay()

    def test_dense_d1_remap(self):
        self._check(1, [2000], 8192)
        self._check(1, [1800], 256)

    def test_dense_d2(self):
        self._check(2, [1800], 256)

    def test_batched_mixed_widths(self):
        self._check(1, [2000, 32], 8192, subset=True)
        self._check(2, [1800, 19], 256, subset=True)
        self._check(2, [1800, 23], 8192, sparse=True, subset=True)

    def test_rejects_understated_csr_stride(self):
        # A row of 33 children would write into the next row if max_children
        # incorrectly allowed the 32-slot minimum stride.
        csr = (
            torch.tensor([0], device="cuda"),
            torch.tensor([0, 33], device="cuda"),
            torch.arange(33, device="cuda"),
            1,
        )
        self.assertIsNone(build_single_trie_metadata(codebook_size=64, sparse_csr=csr))

    def test_sparse_d2(self):
        self._check(2, [2000], 8192, sparse=True)


if __name__ == "__main__":
    unittest.main()
