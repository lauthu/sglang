# SPDX-License-Identifier: Apache-2.0
"""Replay checks for cooperative D0, dense D1 and dense or CSR D2."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.gemm.beam.tiles import num_tiles
from sglang.kernels.ops.gemm.beam.trie_head_projection import (
    fused_trie_head_project,
    merge_tile_stats,
)
from sglang.kernels.ops.sampling.beam.common import supported_arch
from sglang.kernels.ops.sampling.beam.mega import trie as mega_trie
from sglang.kernels.ops.sampling.beam.mega.trie import (
    prepare_trie_decode,
    prepare_trie_prefill,
    try_select_trie,
)
from sglang.kernels.ops.sampling.beam.trie_metadata import build_trie_metadata
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.beam_selection import reference_trie
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_FIXTURE_VOCAB = 151_936
_FIXTURE_TILES = num_tiles(_FIXTURE_VOCAB)


def _tile_stats(raw):
    # Produce K1's pair layout independently for the selector-only fixtures.
    tiles = raw.float().view(len(raw), -1, 128)
    peak = tiles.amax(-1)
    total = (tiles - peak[..., None]).exp().sum(-1)
    return torch.stack((peak, total), dim=-1).view(torch.int64).squeeze(-1)


class TestMegaBeamTrie(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not supported_arch():
            self.skipTest("Cooperative beam selection requires SM90, SM100 or SM120")

    def _assert_selection(self, out, ref):
        self.assertIsNotNone(out)
        for name in type(ref).__struct_fields__:
            actual, expected = getattr(out, name), getattr(ref, name)
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(
                    actual,
                    expected,
                    msg=name,
                    atol=5e-6 if expected.is_floating_point() else 0,
                    rtol=0,
                )
            else:
                self.assertEqual(actual, expected, name)

    def _check_root(
        self, c, widths, *, final=False, empty=False, vocab_size=_FIXTURE_VOCAB
    ):
        # Include leaders outside this launch, in reverse request order.
        leaders = [11, 1, *range(10, 1, -1)][: len(widths)]
        start = 32000
        gen = torch.Generator(device="cuda").manual_seed(1219)
        mask = torch.zeros((1, c), device="cuda", dtype=torch.bool)
        if not empty:
            mask[:, 7::2] = True
        metadata = build_trie_metadata(codebook_size=c, child_masks=mask)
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
            try_select_trie(
                **dict(
                    candidate, leader_logits=logits[:, start : start + c].contiguous()
                )
            )
        )
        self.assertIsNone(
            try_select_trie(
                **candidate,
                leader_tile_stats=priors.new_empty((12, 1), dtype=torch.int64),
            )
        )
        # Reject an oversized cooperative grid before touching output buffers.
        with patch.object(mega_trie, "_trie_prefill_module") as lookup:
            lookup.return_value.capacity = len(widths) - 1
            self.assertIsNone(try_select_trie(**candidate))
            lookup.return_value.launch.assert_not_called()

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

        compare(try_select_trie(**candidate))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = try_select_trie(**candidate)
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

    def test_incompatible_launch_abi(self):
        from sglang.kernels.ops.sampling.beam import launch

        device = torch.device("cuda", torch.cuda.current_device())
        with (
            patch.object(launch, "_check_grid_workspace") as workspace,
            patch.object(launch.cute, "compile") as compile_kernel,
            patch.object(launch, "driver") as driver,
        ):
            workspace.return_value = False
            self.assertIsNone(launch.compile_beam(object(), 2, device))
            compile_kernel.assert_not_called()
            workspace.return_value = True
            ok = driver.CUresult.CUDA_SUCCESS
            driver.cuDeviceGetAttribute.return_value = (ok, 1)
            module = compile_kernel.return_value.to.return_value.jit_module
            module.cuda_library = []
            self.assertIsNone(launch.compile_beam(object(), 2, device))
            module.cuda_library = [1]
            driver.cuLibraryGetKernelCount.return_value = (ok, 1)
            driver.cuLibraryEnumerateKernels.return_value = (ok, [1])
            driver.cuKernelGetFunction.return_value = (ok, 1)
            driver.cuOccupancyMaxActiveBlocksPerMultiprocessor.return_value = (ok, 1)
            driver.cuFuncGetParamInfo.return_value = (ok, 4, 8)  # Misaligned address.
            self.assertIsNone(launch.compile_beam(object(), 2, device))
            driver.cuFuncGetParamInfo.assert_called_once()
            driver.cuLaunchCooperativeKernel.assert_not_called()

    def test_cold_capture_does_not_cache_a_decline(self):
        from sglang.kernels.ops.sampling.beam import launch

        device = torch.device("cuda", torch.cuda.current_device())
        with (
            patch.object(mega_trie._trie_module, "modules", {}),
            patch.object(launch, "compile_beam") as compile_beam,
            patch.object(torch.cuda, "is_current_stream_capturing") as capturing,
        ):
            capturing.return_value = True
            self.assertIsNone(mega_trie._trie_module(device, True, False))
            compile_beam.assert_not_called()
            capturing.return_value = False
            actual = mega_trie._trie_module(device, True, False)
            self.assertIs(actual, compile_beam.return_value)
            capturing.return_value = True
            self.assertIs(mega_trie._trie_module(device, True, False), actual)
            compile_beam.assert_called_once()

    def test_prepare_prefill(self):
        device = torch.device("cuda", torch.cuda.current_device())
        for size in (2047, 2**21 + 1):
            self.assertFalse(prepare_trie_prefill(device, size))
        state = torch.cuda.get_rng_state(device)
        self.assertTrue(prepare_trie_prefill(device, _FIXTURE_VOCAB))
        self.assertTrue(torch.equal(state, torch.cuda.get_rng_state(device)))

    def test_prefill_table(self):
        self._check_root(
            256, [1800, 37, 128, 33, 51, 256, 109, 63, 41], vocab_size=65536
        )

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
        tiles=_FIXTURE_TILES,
        wide_parent=False,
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
            if wide_parent:
                # One more legal child than the 2,048-slot winner buffer.
                mask[1].zero_()
                mask[1, :4098:2] = True
        meta = build_trie_metadata(codebook_size=c, child_masks=mask, sparse_csr=csr)
        self.assertIsNotNone(meta)
        z = torch.randn((physical, c), device=device, generator=gen)
        prior = torch.randn(w, device=device, generator=gen)
        if wide_parent:
            # The last child wins. A single parent supplies the entire first beam.
            z[0, 4096] = 100
            prior[1 : widths[0]] = -torch.inf
        pairs = torch.rand((physical, tiles, 2), device=device, generator=gen)
        pairs[..., 1].mul_(127).add_(1)
        stats = pairs.view(torch.int64).squeeze(-1)
        pitch = max(8, len(widths))
        table = torch.arange((w + 3) * pitch, device=device, dtype=torch.int32).view(
            -1, pitch
        )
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
        self.assertTrue(prepare_trie_decode(device, final=final, sparse=sparse))
        candidate = dict(
            args,
            metadata=meta,
            prepared_only=True,
            leader_tile_stats=stats[:leaders],
            tail_tile_stats=stats[leaders:],
            req_to_token=None if final else table,
        )

        def compare(out):
            self.assertIsNotNone(out)
            norm = merge_tile_stats(stats)
            ref = reference_trie(
                **args,
                leader_normalizer=norm[:leaders],
                tail_normalizer=norm[leaders:],
                req_to_token=None if final else ref_table,
            )
            self._assert_selection(out, ref)
            self.assertTrue(torch.equal(table, ref_table))

        # The prepared index belongs to one catalog, even for identical shapes.
        if sparse:
            other = dict(candidate, sparse_csr=(*csr[:2], csr[2].clone(), csr[3]))
        else:
            other = dict(candidate, child_masks=mask.clone())
        self.assertIsNone(try_select_trie(**other))
        # Non-adjacent K1 views must fall back before modifying KV.
        self.assertIsNone(
            try_select_trie(**dict(candidate, tail_logits=z[leaders:].clone()))
        )
        self.assertIsNone(
            try_select_trie(**dict(candidate, tail_tile_stats=stats[leaders:].clone()))
        )
        if len(widths) > 1:
            # Reject an out-of-range member of an otherwise valid bucket
            # before any group has written back its KV remap.
            invalid = [*tail_starts[:-1], physical]
            self.assertIsNone(try_select_trie(**dict(candidate, tail_starts=invalid)))
        self.assertTrue(torch.equal(table, ref_table))
        compare(try_select_trie(**candidate))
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
            self.assertIsNone(try_select_trie(**dict(candidate, prefix_codes=invalid)))
            self.assertTrue(torch.equal(table, ref_table))
            compare(try_select_trie(**candidate))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = try_select_trie(**candidate)

        def replay():
            if len(widths) > 1:
                for dst, src in zip(
                    candidate["cum_logprobs"], prior.split(widths), strict=True
                ):
                    dst.copy_(src)
            graph.replay()
            compare(out)

        # A new maximum in the last vocabulary tile must affect scores on replay.
        pairs[::2, -1, 0] = 20
        replay()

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
        meta = build_trie_metadata(codebook_size=c, sparse_csr=csr)
        stats = _tile_stats(raw)
        out = try_select_trie(
            metadata=meta,
            leader_logits=sid[:1],
            tail_logits=sid[1:],
            leader_tile_stats=stats[:1],
            tail_tile_stats=stats[1:],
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

    def test_sparse_metadata_at_capacity(self):
        # Many duplicates must not hide the last valid child in a physical row.
        slots = 16383
        csr = (
            torch.zeros(1, device="cuda", dtype=torch.int32),
            torch.tensor([0, slots], device="cuda", dtype=torch.int32),
            torch.arange(65 - slots, 65, device="cuda").clamp_min(0),
            slots,
        )
        meta = build_trie_metadata(codebook_size=512, sparse_csr=csr)
        self.assertIsNotNone(meta)
        self.assertEqual(meta.children.tolist(), list(range(65)))
        self.assertIsNone(
            build_trie_metadata(codebook_size=512, sparse_csr=(*csr[:3], slots + 1))
        )

    def test_dense_d1_remap(self):
        self._check(1, [2000], 8192)
        self._check(1, [1800], 256)

    def _pruning_weights(self, vocab, hidden_size):
        from sglang.kernels.ops.sampling.beam.d1_pruning import (
            supports_conditional_graphs,
        )
        from sglang.srt.utils.device import get_cuda_version

        device = torch.device("cuda", torch.cuda.current_device())
        if get_cuda_version() < (12, 8) or not supports_conditional_graphs():
            self.skipTest("D1 pruning requires CUDA 12.8+ and conditional graphs")
        gen = torch.Generator(device=device).manual_seed(1221)
        weight = torch.empty((vocab, hidden_size), device=device, dtype=torch.bfloat16)
        return weight.normal_(std=0.02, generator=gen), gen

    def test_d1_projection_plans_replay(self):
        from sglang.kernels.ops.sampling.beam.d1_pruning import D1ProjectionGraph
        from sglang.kernels.ops.sampling.beam.d1_pruning.plans import D1ProjectionPlans

        vocab, c, start = 176384, 8192, 151669
        weight, gen = self._pruning_weights(vocab, 2048)
        device = weight.device
        major, _ = torch.cuda.get_device_capability(device)
        mask = torch.zeros((c, c), device=device, dtype=torch.bool)
        mask[:, 7::128] = True
        meta = build_trie_metadata(child_masks=mask, codebook_size=c)

        # Two single widths coexist. On SM120, W=768 needs a different
        # retention grain. On SM90/100, W=1034 shares a bucket with two W=517.
        single = ((512,), (1,))
        wide = ((768 if major == 12 else 1034,), (1,))
        cases = [(single, [0]), (wide, [2])]
        if major in (9, 10):
            mixed = ((517,) * 5, (1, 2, 1, 2, 1))
            pair = ((517, 517), (1, 1))
            cases.extend(
                [
                    (mixed, [0, 2, 1]),
                    (pair, [2, 2]),
                    (mixed, [2, 1, 0]),
                    (pair, [1, 0]),
                    (((1034, 512), (1, 2)), [2]),
                    (((512, 1034), (1, 1)), [0, 1]),
                    (mixed, [0, 0, 0]),
                    (mixed, [2, 2, 2]),
                ]
            )
        cases.extend([(wide, [1]), (single, [2])])
        plans = D1ProjectionPlans()
        # Register each constituent width and the total physical row buckets.
        buckets = {w for (ws, _), _routes in cases for w in ws}
        buckets.update(sum(ws) for (ws, _), _routes in cases)
        if major == 12:
            buckets.add(5 * 512)  # A valid multiple on SM90/100.
        inputs = {n: weight.new_empty((n, 2048)) for n in buckets}
        for hidden in inputs.values():
            plans.record(
                SimpleNamespace(hidden=hidden, weight=weight, token_start=start)
            )
        plans.prepare(meta, 7, fixed=None)
        self.assertEqual(len({g.logits.data_ptr() for g in plans.graphs.values()}), 1)
        for key in (single, wide):
            self.assertIsInstance(plans.graphs[key], D1ProjectionGraph)
        if major == 12:
            self.assertEqual(set(plans.graphs), {single, wide})
            self.assertEqual(plans.graphs[wide].kept, 384)

        # Routes 0/1/2 force acceptance, full projection and omitted-row repair.
        # Every replay overwrites the previous layout's input and stats.
        for key, routes in cases:
            graph = plans.graphs[key]
            widths, depths = key
            levels = torch.empty(sum(widths), device=device, dtype=torch.int64)
            tail = len(widths)
            groups, prefixes = [], []
            for i, (w, d) in enumerate(zip(widths, depths, strict=True)):
                rows = torch.tensor([i, *range(tail, tail + w - 1)], device=device)
                tail += w - 1
                levels[rows] = d
                if d == 1:
                    groups.append(rows)
                    prefixes.append(
                        torch.randperm(c, device=device, generator=gen)[:w, None]
                    )

            hidden = inputs[sum(widths)].normal_(std=0.25, generator=gen)
            priors = []
            for rows, route in zip(groups, routes, strict=True):
                prior = torch.zeros(len(rows), device=device, dtype=torch.float32)
                if route == 0:
                    prior[:-128] = -80
                elif route == 1:
                    hidden[rows[0], -1] = 129
                priors.append(prior)
            ref_z, ref_stats = fused_trie_head_project(
                hidden,
                weight,
                levels,
                vocab_size=vocab,
                token_start=start,
                codebook_size=c,
                defer_merge=True,
            )
            args = hidden, weight, start, widths, depths, prefixes, priors
            z, stats = plans.project(*args, 7)
            self.assertEqual(graph.routes.tolist(), routes)
            sentinel = priors[0].new_tensor([1e10, 1.0]).view(torch.int64)
            orders, kept = graph.ids, graph.kept
            if len(widths) == 1:
                orders, kept = (orders,), (kept,)
            for rows, ids, k, route in zip(groups, orders, kept, routes, strict=True):
                if route == 0:
                    ref_stats[rows[ids[k:].long()]] = sentinel
            self.assertTrue(torch.equal(z.view(torch.int32), ref_z.view(torch.int32)))
            self.assertTrue(torch.equal(stats, ref_stats))

        # A stale epoch and a cleared runner must both decline without recapture.
        self.assertIsNone(plans.project(*args, 8))
        plans.clear()
        self.assertIsNone(plans.project(*args, 7))

    def test_dense_d1_pruning_replay(self):
        for w, hidden_size, c, vocab, start in (
            (516, 2048, 8192, 176384, 151669),
            (516, 2048, 8192, 151936, 127360),  # Dense, tile-aligned SM100 output.
            (516, 1024, 256, 151936, 151040),  # Tile-aligned SID band, W > C.
            (516, 4096, 4096, 196608, 151669),
            (517, 1536, 1000, 152001, 148005),  # Partial rank CTA and vocab tile.
            (517, 1032, 129, 387, 0),  # Odd strides and just three codebooks.
            (517, 1024, 64, 151936, 0),  # D1 shares the first tile.
            (517, 1024, 33, 4093, 3994),  # D1 shares the partial last tile.
        ):
            with self.subTest(w=w, hidden_size=hidden_size, c=c, vocab=vocab):
                self._check_d1_pruning(w, hidden_size, c, vocab, start)

    def _check_d1_pruning(self, w, hidden_size, c, vocab, start):
        from sglang.kernels.ops.sampling.beam.d1_pruning import D1ProjectionGraph

        weight, gen = self._pruning_weights(vocab, hidden_size)
        device = weight.device
        mask = torch.zeros((c, c), device=device, dtype=torch.bool)
        # Even the last 64 parents alone must be able to supply W winners.
        stride = min(128, c // 16)
        mask[:, 7::stride] = True
        mask[::2, 9::stride] = True
        meta = build_trie_metadata(child_masks=mask, codebook_size=c)
        self.assertIsNotNone(meta)
        graph = D1ProjectionGraph(weight, w, start, meta)
        # The omitted rows span three 128-row tiles, including a partial
        # last tile and an incomplete two-CTA cluster on Hopper.
        self.assertEqual(graph.kept, 256)
        index = torch.arange(w, dtype=graph.ids.dtype, device=device)
        depths = torch.ones(w, device=device, dtype=torch.int64)
        rows = torch.randperm(w, device=device, generator=gen) + 1
        table = torch.arange((w + 2) * 8, device=device, dtype=torch.int32).view(-1, 8)

        def select(z, stats, kv, prefix, prior):
            return try_select_trie(
                metadata=meta,
                leader_logits=z[:1],
                tail_logits=z[1:],
                leader_tile_stats=stats[:1],
                tail_tile_stats=stats[1:],
                leader_rows=[0],
                tail_starts=[0],
                beam_widths=[w],
                prefix_codes=prefix,
                cum_logprobs=prior,
                depth=1,
                final=False,
                codebook_size=c,
                token_start=start + c,
                child_masks=mask,
                kv_rows=rows,
                kv_starts=[3],
                kv_len=1,
                req_to_token=kv,
            )

        # Change the rank permutation and branch on each replay. Compare the
        # packed words in original row order, including both halves on repair.
        for case, route in (
            ("one_class", 0),
            ("tie", 2),
            ("invalid", 1),
            ("flat", 2),
            ("late", 0),
        ):
            hidden = weight.new_empty((w, hidden_size)).normal_(std=0.25, generator=gen)
            prefix = torch.randperm(max(c, w), device=device, generator=gen)
            prefix = prefix[:w, None] % c
            prior = torch.full((w,), -80.0, dtype=torch.float32, device=device)
            if case == "one_class":
                # All 128 preferred rows must fit, even though the old
                # row & 40 quota would have admitted only 64 of them.
                prior[(index & 40) == 40] = 0
            elif case == "tie":
                # One parent supplies at most 128 children. The others tie
                # the cutoff after FP32 rounding, so repair must run.
                prior.fill_(-(2.0**29))
                prior[-1] = 0
            elif case == "flat":
                # Similar priors give overlapping bounds and a nontrivial
                # permutation in both the retained and the omitted GEMMs.
                prior.zero_()
            else:
                prior[-64:] = 0
            if case == "invalid":
                hidden[0, -1] = 129  # Check the last vector of every hidden size.

            ref_z, ref_stats = fused_trie_head_project(
                hidden,
                weight,
                depths,
                vocab_size=vocab,
                token_start=start,
                codebook_size=c,
                defer_merge=True,
            )
            ref_kv, kv = table.clone(), table.clone()
            ref = select(ref_z, ref_stats, ref_kv, prefix, prior)
            self.assertIsNotNone(ref)
            z, stats = graph.replay(hidden, (prefix,), (prior,))
            self.assertEqual(graph.route.item(), route, case)
            order = torch.argsort(graph._upper, descending=True, stable=True)
            self.assertTrue(torch.equal(graph.ids.long(), order), case)
            if route != 1:
                # Check every parent against its best legal full-vocabulary
                # score before replacing omitted statistics with sentinels.
                mx, lse = merge_tile_stats(ref_stats).unbind(1)
                best = ref_z.masked_fill(~mask[prefix[:, 0]], -torch.inf).amax(1)
                self.assertTrue(
                    (graph._upper >= prior + ((best - mx) - lse)).all().item(), case
                )
            if case == "one_class":
                self.assertTrue(((graph.ids[:128] & 40) == 40).all().item())
            elif case == "tie":
                # Equal upper bounds are ordered by original row ID.
                self.assertTrue(torch.equal(graph.ids, index.roll(1)))
            elif case == "flat":
                moved = (graph.ids ^ index) & 40
                for part in (moved[: graph.kept], moved[graph.kept :]):
                    self.assertTrue((part == 40).any().item())
            self.assertTrue(torch.equal(z.view(torch.int32), ref_z.view(torch.int32)))
            if route == 0:
                omitted = graph.ids[graph.kept :]
                self.assertFalse(torch.isin(ref.parent_idx, omitted).any().item())
                sentinel = prior.new_tensor([1.0e10, 1.0]).view(torch.int64)
                ref_stats[omitted] = sentinel
            self.assertTrue(torch.equal(stats, ref_stats), case)
            self._assert_selection(select(z, stats, kv, prefix, prior), ref)
            self.assertTrue(torch.equal(kv, ref_kv))

    def test_dense_d2(self):
        self._check(2, [1800], 256)

    def test_batched_equal_widths(self):
        self._check(1, [64] * 8, 256)

    def test_batched_mixed_widths(self):
        # Exercise widths both above and below the maximum degree of 32.
        self._check(1, [19, 20, 128, 19], 256, subset=True)
        self._check(1, [2000, 32], 8192, subset=True)
        self._check(2, [1800, 19], 256, subset=True)
        self._check(2, [1800, 23], 8192, sparse=True, subset=True)

    def test_wide_parent_supplies_all_winners(self):
        # Replay random logits, exact ties, masked children and dead parents.
        for widths in ([64], [64, 64], [64, 65]):
            with self.subTest(widths=widths):
                self._check(1, widths, 8192, wide_parent=True)

    def test_persistent_decode_more_than_eight_groups(self):
        widths = [64, 37, 51, 129, 255, 256, 257, 67, 65, 128, 513]
        self._check(1, widths, 256, subset=True)
        self._check(2, widths, 8192, sparse=True, subset=True)

    def test_persistent_team_boundaries(self):
        # Missing even one CTA from the final team would deadlock its barrier.
        for n in (4, 9, 32):
            widths = ([512, 1024, 2000] * 11)[:n]
            for capacity in (1, 3, 9, 37, 528, 592):
                starts = mega_trie._team_offsets(widths, capacity)
                self.assertEqual(len(starts), min(capacity, n) + 1)
                self.assertEqual((starts[0], starts[-1]), (0, capacity))
                self.assertTrue(
                    all(a < b for a, b in zip(starts[:-1], starts[1:], strict=True))
                )
        # After reserving one CTA per team, distribute seven in a 1:2:4 ratio.
        self.assertEqual(
            list(mega_trie._team_offsets([512, 1024, 2048], 10)), [0, 2, 5, 10]
        )

    def test_persistent_reuses_resident_ctas(self):
        # Limit the cooperative launch to three CTAs. Each CTA must finish
        # several independent requests without re-entering the grid barrier.
        compile_module = mega_trie._trie_module

        def limited(*args, **kwargs):
            module = compile_module(*args, **kwargs)
            return Mock(capacity=3, launch=module.launch)

        with patch.object(mega_trie, "_trie_module", side_effect=limited):
            widths = [33, 257, 67, 65, 128, 513, 32]
            self._check(1, widths, 256, subset=True)
            self._check(2, widths, 8192, sparse=True, subset=True)

    def test_uniform_decode_falls_back_to_table(self):
        device = torch.device("cuda", torch.cuda.current_device())
        inline_key = (device, False, False, False)  # Dense D1, inline.
        for inline in (None, Mock(capacity=1)):
            with (
                self.subTest(inline=inline),
                patch.dict(mega_trie._trie_module.modules, {inline_key: inline}),
            ):
                self._check(1, [64, 64], 256)

    def test_uniform_decode_with_device_table(self):
        self._check(1, [256] * 16, 256)
        self._check(2, [64] * 9, 8192, sparse=True)

    def test_variable_tiles_and_late_leaders(self):
        self._check(1, [64, 19], 256, subset=10, tiles=1002)
        self._check(2, [49, 21], 256, subset=8, tiles=1188)
        self._check(2, [43, 13], 8192, sparse=True, subset=9, tiles=2000)

    def test_rejects_invalid_csr(self):
        # The maximum number of children bounds the candidate scratch space.
        csr = (
            torch.tensor([0], device="cuda"),
            torch.tensor([0, 33], device="cuda"),
            torch.arange(33, device="cuda"),
            1,
        )
        self.assertIsNone(build_trie_metadata(codebook_size=64, sparse_csr=csr))

        # Deduplication in the compact index requires sorted siblings.
        unsorted = (
            torch.tensor([0], device="cuda"),
            torch.tensor([0, 3], device="cuda"),
            torch.tensor([1, 2, 1], device="cuda"),
            3,
        )
        self.assertIsNone(build_trie_metadata(codebook_size=64, sparse_csr=unsorted))

    def test_sparse_d2(self):
        self._check(2, [2000], 8192, sparse=True)


if __name__ == "__main__":
    unittest.main()
