# SPDX-License-Identifier: Apache-2.0
"""Bitwise checks for cooperative D0, dense D1 and dense or CSR D2."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling import _single_beam_trie
from sglang.kernels.ops.sampling._single_beam import supported_arch
from sglang.kernels.ops.sampling._single_beam_trie import (
    _PREFILL_CALIBRATION,
    build_single_trie_metadata,
    prepare_trie_decode,
    prepare_trie_prefill,
    try_select_single_trie,
)
from sglang.kernels.ops.sampling._single_trie_norm import prepare_trie_norm
from sglang.srt.beam_search.trie_output_head import normalize_trie_logits
from sglang.srt.layers.logsumexp import row_logsumexp
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.beam_selection import reference_trie
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSingleBeamTrie(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not supported_arch():
            self.skipTest("Cooperative beam selection requires SM90, SM100 or SM120")

    def _assert_selection(self, out, ref):
        self.assertIsNotNone(out)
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
                    torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
                    name,
                )

    def _check_root(self, c, widths, *, final=False, empty=False, vocab_size=151936):
        # Include leaders outside this launch, in reverse request order.
        leaders = [11, 1][: len(widths)]
        start = 32000
        gen = torch.Generator(device="cuda").manual_seed(1219)
        mask = torch.zeros((1, c), device="cuda", dtype=torch.bool)
        if not empty:
            mask[:, 7::2] = True
        metadata = build_single_trie_metadata(codebook_size=c, child_masks=mask)
        self.assertIsNotNone(metadata)
        logits = torch.randn((12, vocab_size), device="cuda", generator=gen)
        self.assertTrue(prepare_trie_prefill(logits.device, vocab_size))
        priors = torch.randn(len(widths), device="cuda", generator=gen)
        args = {
            "leader_rows": leaders,
            "beam_widths": widths,
            "depth": 0,
            "final": final,
            "codebook_size": c,
            "token_start": start,
            "child_masks": mask,
        }

        candidate = dict(
            **args,
            metadata=metadata,
            cum_logprobs=priors.split(1),
            leader_logits=logits,
        )
        self.assertIsNone(
            try_select_single_trie(
                **dict(
                    candidate, leader_logits=logits[:, start : start + c].contiguous()
                )
            )
        )
        self.assertIsNone(
            try_select_single_trie(
                **candidate,
                leader_tile_stats=priors.new_empty((12, 1), dtype=torch.int64),
            )
        )
        with patch.dict(_PREFILL_CALIBRATION, clear=True):
            self.assertIsNone(try_select_single_trie(**candidate))

        def compare(out):
            compact = logits[:, start : start + c].contiguous()
            lse = torch.cat([torch.logsumexp(x, dim=-1) for x in logits.split(1)])
            ref = reference_trie(
                **args,
                leader_logits=compact,
                leader_normalizer=torch.nn.functional.pad(lse[:, None], (1, 0)),
                cum_logprobs=priors,
                prefix_codes=priors.new_empty((len(widths), 0), dtype=torch.int64),
            )
            self._assert_selection(out, ref)

        compare(try_select_single_trie(**candidate))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = try_select_single_trie(**candidate)
        # Raw FP32 logits can differ by 1 ULP yet tie after subtracting logsumexp.
        # More ties than the rank buffer can hold force index refinement.
        logits.zero_()
        logits[:, start + 7] = 1.0
        logits[:, start + 9] = 1.0 + 2**-23
        graph.replay()
        compare(out)
        # A dead parent and a model-masked legal child have distinct fallback
        # behavior. W > C also duplicates the best code with a -inf score.
        logits[:, start + 7 : start + c : 4] = -torch.inf
        priors[0] = -torch.inf
        graph.replay()
        compare(out)

    def test_prepare_prefill(self):
        device = torch.device("cuda", torch.cuda.current_device())
        self.assertFalse(prepare_trie_prefill(device, 2047))
        self.assertFalse(prepare_trie_prefill(device, 2**21 + 1))
        state = torch.cuda.get_rng_state(device)
        with patch.dict(_PREFILL_CALIBRATION, clear=True):
            self.assertTrue(prepare_trie_prefill(device, 151936))
            with patch.object(_single_beam_trie, "_try_select_prefill") as select:
                # Return an obviously wrong score to check that calibration
                # detects a mismatch for a new V and caches a rejection.
                select.return_value.cum_logprobs = torch.zeros(2, device=device)
                self.assertTrue(prepare_trie_prefill(device, 151936))
                select.assert_not_called()
                self.assertFalse(prepare_trie_prefill(device, 151937))
                self.assertTrue(select.called)
                select.reset_mock()
                self.assertFalse(prepare_trie_prefill(device, 151937))
                select.assert_not_called()
        self.assertTrue(torch.equal(state, torch.cuda.get_rng_state(device)))

    def test_prefill(self):
        self._check_root(8192, [2000, 19])
        self._check_root(256, [1800, 37])
        self._check_root(256, [1800], final=True, empty=True)
        self._check_root(256, [128, 17], vocab_size=128257)

    def _check(
        self,
        depth,
        widths,
        c,
        *,
        sparse=False,
        subset=False,
        tiles=1187,
        retained_vocab=None,
    ):
        # K1 retains requests in other chunks and at other depths.
        # Neither the leaders nor the tails in this launch need be adjacent.
        w = sum(widths)
        physical = w + 4 * int(subset)
        leaders = len(widths) + int(subset)
        leader_rows = []
        tail_starts = []
        tail = 0
        for i, width in enumerate(widths):
            leader_rows.append(i + (int(subset) if i > 0 else 0))
            tail_starts.append(tail)
            tail += width - 1
            if subset and i == 0:
                tail += 3 * int(subset)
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
        if retained_vocab is None:
            z = torch.randn((physical, c), device=device, generator=gen)
            prior = torch.randn(w, device=device, generator=gen)
            pairs = torch.rand((physical, tiles, 2), device=device, generator=gen)
            pairs[..., 1].mul_(127).add_(1)
            stats = pairs.view(torch.int64).squeeze(-1)
            token_start = 32000
        else:
            self.assertTrue(prepare_trie_norm(device, retained_vocab, row_logsumexp))
            self.assertTrue(
                prepare_trie_decode(
                    device,
                    final=final,
                    sparse=sparse,
                    max_degree=meta.max_degree,
                    width=min(widths),
                    retain_logits=True,
                )
            )
            stats = torch.randn(
                (physical, retained_vocab),
                device=device,
                generator=gen,
                dtype=torch.bfloat16,
            )
            token_start = 128
            z = stats[:, token_start : token_start + c].float().contiguous()
            prior = torch.randn(w, device=device, generator=gen)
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
            "token_start": token_start,
            "child_masks": mask,
            "sparse_csr": csr,
            "kv_rows": None if final else rows,
            "kv_starts": None if final else list(range(len(widths))),
            "kv_len": 0 if final else 1,
        }
        candidate = dict(
            args,
            metadata=meta,
            leader_tile_stats=stats[:leaders] if retained_vocab is None else None,
            tail_tile_stats=stats[leaders:] if retained_vocab is None else None,
            vocab_logits=stats if retained_vocab is not None else None,
            req_to_token=None if final else table,
        )

        if retained_vocab is not None:
            candidate["prepared_only"] = True
            if not final:
                # A short tail selects a different Triton reduction tree. Decline
                # before writing any of this batch's KV slots.
                short = stats[:, : 8192 + 128].contiguous()
                self.assertFalse(
                    prepare_trie_norm(device, short.shape[1], row_logsumexp)
                )
                self.assertIsNone(
                    try_select_single_trie(
                        **dict(
                            candidate,
                            vocab_logits=short,
                        )
                    )
                )
                self.assertTrue(torch.equal(table, ref_table))

        def compare(out):
            self.assertIsNotNone(out)
            norm = (
                normalize_trie_logits(stats)
                if retained_vocab is not None
                else merge_tile_stats(stats, pack_tile_max=False)
            )
            ref = reference_trie(
                **args,
                leader_normalizer=norm[:leaders],
                tail_normalizer=norm[leaders:],
                req_to_token=None if final else ref_table,
            )
            self._assert_selection(out, ref)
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

        if retained_vocab is not None:
            # Alter only the last partial chunk, outside the SID range. Replaying
            # must re-read it and fold logaddexp in the original 8K chunk order.
            stats[::2, -1] = 20
            replay()
            return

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
        # A fully masked parent has max = -inf. Its log probability must
        # stay -inf even when the row subtraction would produce NaN.
        pairs[leader_rows[0], :, 0] = -torch.inf
        pairs[leader_rows[0], :, 1] = 0
        z[tail_starts[0] + leaders].zero_()
        replay()

    def test_retained_vocab(self):
        # Include physical rows owned by another launch between the two groups.
        # A single 16K reduction or a different merge order changes score bits.
        for depth, sparse, c, chunks in (
            (1, False, 256, 1),
            (2, False, 256, 2),
            (2, True, 8192, 2),
        ):
            with self.subTest(depth=depth, sparse=sparse):
                self._check(
                    depth,
                    [64, 48],
                    c,
                    sparse=sparse,
                    subset=True,
                    retained_vocab=chunks * 8192 + 4480,
                )

    def test_retained_logits_preserve_local_order_at_global_cutoff(self):
        # Only 63 of the 64 tied scores from the first parent can survive.
        # Its logits remain distinct in BF16 and all round to the same
        # value after subtracting 10. Local top-k orders them by raw logit.
        w, c, start = 64, 512, 128
        raw = torch.full((w, 8192), -32, dtype=torch.bfloat16, device="cuda")
        raw[:, 0] = 10
        raw[0, start : start + 65] = torch.arange(65, device="cuda") * 2**-29
        raw[1, start] = 8
        sid = raw[:, start : start + c].float().contiguous()
        mask = torch.zeros((c, c), dtype=torch.bool, device="cuda")
        mask[0, :65] = True
        mask[1, 0] = True
        prior = torch.full((w,), -torch.inf, device="cuda")
        prior[:2] = 0
        prefix = torch.arange(w, device="cuda")
        table = prefix.int().view(w, 1)
        meta = build_single_trie_metadata(codebook_size=c, child_masks=mask)
        self.assertTrue(prepare_trie_norm(raw.device, raw.shape[1], row_logsumexp))
        out = try_select_single_trie(
            metadata=meta,
            leader_logits=sid[:1],
            tail_logits=sid[1:],
            vocab_logits=raw,
            leader_rows=[0],
            tail_starts=[0],
            beam_widths=[w],
            prefix_codes=prefix[:, None],
            cum_logprobs=prior,
            depth=1,
            final=False,
            codebook_size=c,
            token_start=start,
            child_masks=mask,
            sparse_csr=None,
            req_to_token=table,
            kv_rows=prefix,
            kv_starts=[0],
            kv_len=1,
        )
        self.assertIsNotNone(out)
        maxima, log_sums = row_logsumexp(raw)
        vals, ids = sid.masked_fill(~mask[:w], -torch.inf).topk(w)
        scores = prior[:, None] + ((vals - maxima[:, None]) - log_sums[:, None])
        expected, slots = scores.flatten().topk(w)
        self.assertEqual((ids.flatten()[slots] == 1).sum().item(), 0)
        self.assertTrue(torch.equal(out.tokens, ids.flatten()[slots] + start))
        self.assertTrue(torch.equal(out.parent_idx, slots // w))
        self.assertTrue(torch.equal(table.flatten(), (slots // w).int()))
        self.assertTrue(
            torch.equal(out.cum_logprobs.view(torch.int32), expected.view(torch.int32))
        )

    def test_sparse_padding_uses_codebook_width(self):
        # A CSR row with one legal but masked code has W fallback positions
        # in the original C-wide mask, even when its physical stride is 32.
        w, c, start = 64, 256, 128
        raw = torch.zeros((w, 8192), dtype=torch.bfloat16, device="cuda")
        raw[:, start + 7] = -torch.inf
        sid = raw[:, start : start + c].float().contiguous()
        csr = (
            torch.tensor([0], device="cuda", dtype=torch.int32),
            torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            torch.tensor([7], device="cuda", dtype=torch.int16),
            1,
        )
        meta = build_single_trie_metadata(codebook_size=c, sparse_csr=csr)
        self.assertTrue(prepare_trie_norm(raw.device, raw.shape[1], row_logsumexp))
        out = try_select_single_trie(
            metadata=meta,
            leader_logits=sid[:1],
            tail_logits=sid[1:],
            vocab_logits=raw,
            leader_rows=[0],
            tail_starts=[0],
            beam_widths=[w],
            prefix_codes=torch.zeros((w, 2), device="cuda", dtype=torch.long),
            cum_logprobs=torch.zeros(w, device="cuda"),
            depth=2,
            final=True,
            codebook_size=c,
            token_start=start,
            sparse_csr=csr,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.tokens.tolist(), [start + 7] * w)
        self.assertEqual(out.parent_idx.tolist(), [0] * w)
        self.assertTrue(out.cum_logprobs.isneginf().all().item())

    def test_raw_cutoff_before_rounded_ties(self):
        # A larger raw logit can tie a smaller one after subtracting the
        # row max. The original per-row topk already discarded the smaller
        # value. Global ranking must not reintroduce it by flat index.
        w, c = 64, 512
        device = torch.device("cuda", torch.cuda.current_device())
        z = torch.zeros((w, c), device=device)
        prior = torch.full((w,), -torch.inf, device=device)
        prior[0] = 0
        pairs = torch.zeros((w, 1187, 2), device=device)
        pairs[:, :, 0] = -torch.inf
        pairs[:, 0, 0] = 10
        pairs[:, 0, 1] = 1
        stats = pairs.view(torch.int64).squeeze(-1)
        for depth, sparse in ((1, False), (2, False), (2, True)):
            with self.subTest(depth=depth, sparse=sparse):
                final = depth == 2
                mask, csr = None, None
                z[0, :65] = torch.arange(65, device=device) * 2**-29
                expected = list(range(1, 65))
                if sparse:
                    # A repeated child leaves a gap in the physical slots.
                    # The last valid child occupies physical slot 16382.
                    # Its compact index is only 64 after deduplication.
                    slots = 16383
                    csr = (
                        torch.zeros(1, device=device, dtype=torch.int32),
                        torch.tensor([0, slots], device=device, dtype=torch.int32),
                        torch.arange(65 - slots, 65, device=device).clamp_min(0),
                        slots,
                    )
                    self.assertIsNone(
                        build_single_trie_metadata(
                            codebook_size=c,
                            child_masks=None,
                            sparse_csr=(*csr[:3], slots + 1),
                        )
                    )
                else:
                    # The dense D2 mask is 128 MiB but its index is tiny.
                    mask = torch.zeros((c**depth, c), device=device, dtype=torch.bool)
                    if final:
                        # A tie spanning two CTA iterations must retain all
                        # three larger logits and use index order for the rest.
                        mask[0] = True
                        z[0] = 2**-29
                        z[0, -3:] = 2**-28
                        expected = [*range(w - 3), *range(c - 3, c)]
                    else:
                        mask[0, :65] = True
                meta = build_single_trie_metadata(
                    codebook_size=c, child_masks=mask, sparse_csr=csr
                )
                self.assertIsNotNone(meta)
                self.assertTrue(
                    prepare_trie_decode(
                        device,
                        final=final,
                        sparse=sparse,
                        max_degree=meta.max_degree,
                        width=w,
                    )
                )
                table = torch.arange(w, device=device, dtype=torch.int32).view(w, 1)
                out = try_select_single_trie(
                    metadata=meta,
                    leader_logits=z[:1],
                    tail_logits=z[1:],
                    leader_tile_stats=stats[:1],
                    tail_tile_stats=stats[1:],
                    leader_rows=[0],
                    tail_starts=[0],
                    beam_widths=[w],
                    prefix_codes=torch.zeros(
                        (w, depth), device=device, dtype=torch.long
                    ),
                    cum_logprobs=prior,
                    depth=depth,
                    final=final,
                    codebook_size=c,
                    token_start=32000,
                    child_masks=mask,
                    sparse_csr=csr,
                    req_to_token=None if final else table,
                    kv_rows=None if final else torch.arange(w, device=device),
                    kv_starts=None if final else [0],
                    kv_len=0 if final else 1,
                    prepared_only=True,
                )
                self.assertIsNotNone(out)
                self.assertEqual((out.tokens - 32000).tolist(), expected)
                self.assertEqual(out.parent_idx.tolist(), [0] * w)
                self.assertEqual(out.cum_logprobs.tolist(), [-10.0] * w)
                if not final:
                    self.assertEqual(table.flatten().tolist(), [0] * w)

    def test_dense_d1_remap(self):
        self._check(1, [2000], 8192)
        self._check(1, [1800], 256)

    def test_dense_d2(self):
        self._check(2, [1800], 256)

    def test_batched_mixed_widths(self):
        self._check(1, [2000, 32], 8192, subset=True)
        self._check(2, [1800, 19], 256, subset=True)
        self._check(2, [1800, 23], 8192, sparse=True, subset=True)

    def test_variable_tiles_and_late_leaders(self):
        self._check(1, [64, 19], 256, subset=10, tiles=1002)
        self._check(2, [49, 21], 256, subset=8, tiles=1188)
        self._check(2, [43, 13], 8192, sparse=True, subset=9, tiles=2000)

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
