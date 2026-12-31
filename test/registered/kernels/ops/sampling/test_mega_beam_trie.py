# SPDX-License-Identifier: Apache-2.0
"""Replay checks for cooperative D0, dense D1 and dense or CSR D2."""

import unittest
import weakref
from pathlib import Path
from unittest.mock import Mock, call, patch

import torch

from sglang.kernels.ops.gemm.beam.tiles import num_tiles
from sglang.kernels.ops.gemm.beam.trie_head_projection import merge_tile_stats
from sglang.kernels.ops.sampling.beam import common
from sglang.kernels.ops.sampling.beam.common import (
    MAX_INLINE_BEAM_GROUPS,
    MAX_WINNERS,
    RADIX_BINS,
    RADIX_PASSES_PER_64_BITS,
    RADIX_STATE_I32_COUNT,
    THREADS_PER_CTA,
    supported_arch,
    trie_workspace_size_u64,
)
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


def _tile_stats(vocab_logits):
    # Produce K1's pair layout independently for the selector-only fixtures.
    tiles = vocab_logits.float().view(len(vocab_logits), -1, 128)
    peak = tiles.amax(-1)
    total = (tiles - peak[..., None]).exp().sum(-1)
    return torch.stack((peak, total), dim=-1).view(torch.int64).squeeze(-1)


class TestBeamLaunchArguments(CustomTestCase):
    def test_pinned_allocation_errors(self):
        error = torch.AcceleratorError("cudaHostAlloc failed")
        with patch.object(torch, "tensor", side_effect=error):
            error.error_code = 2  # cudaErrorMemoryAllocation
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                common.upload_records([], "cuda")
            error.error_code = 700  # cudaErrorIllegalAddress
            with self.assertRaises(torch.AcceleratorError) as caught:
                common.upload_records([], "cuda")
            self.assertIs(caught.exception, error)

    def test_decode_segment_retains_prefixes_across_upload_retry(self):
        widths = [2, 3]
        logits = torch.empty(sum(widths), 8)
        prefixes = common.beam_group_tensors(
            torch.zeros(sum(widths), 2, dtype=torch.int64),
            widths,
            logits.device,
            torch.int64,
            tail=(2,),
        )
        owner = weakref.ref(prefixes.owners[0])
        segment = common.BeamProjection(logits, 2).segment_args(
            widths,
            leader_rows=[0, 1],
            tail_starts=[0, 1],
            cum_logprobs=torch.zeros(sum(widths)),
            is_prefill=False,
            limits=(2, 8),
            prefixes=prefixes,
        )
        del prefixes
        self.assertIsNotNone(owner())
        records = segment.records.copy()
        module = Mock()
        with patch.object(
            common,
            "upload_records",
            side_effect=[torch.cuda.OutOfMemoryError(), Mock()],
        ) as upload:
            self.assertFalse(segment.launch(module, 4, cta_group_offsets=[0, 2, 4]))
            self.assertTrue(segment.launch(module, 3, cta_group_offsets=[0, 1, 3]))
        self.assertEqual(segment.records, records)
        self.assertEqual(
            upload.call_args_list,
            [
                call([*records, 0, 2, 4], logits.device),
                call([*records, 0, 1, 3], logits.device),
            ],
        )
        module.launch.assert_called_once()

    def test_record_upload_survives_pinned_buffer_reuse(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA graph capture requires CUDA")
        # Capture only integer payloads. A stale host copy must be observable
        # without ever treating a corrupt descriptor as a device pointer.
        count = 97
        payload = torch.arange(count, dtype=torch.int64)
        beam_group_records = payload.tolist()
        with torch.cuda.stream(torch.cuda.Stream()):
            warm = common.upload_records(beam_group_records, "cuda")
            self.assertTrue(torch.equal(warm.cpu(), payload))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                device_records = common.upload_records(beam_group_records, "cuda")
            for poison in (-2, -3):
                buffers = [
                    torch.empty(count, dtype=torch.int64, pin_memory=True).fill_(poison)
                    for _ in range(128)
                ]
                device_records.fill_(-1)
                graph.replay()
                self.assertTrue(torch.equal(device_records.cpu(), payload))
                del buffers

    def test_rejected_segments_are_bisected_once(self):
        from sglang.srt.beam_search.mega_selection import launch_mega_segments

        entries = list(range(65))
        attempts = []

        def decline(step, segment):
            attempts.append(segment)

        self.assertEqual(list(launch_mega_segments({0: entries}, decline)), [])
        self.assertEqual(len(attempts), 2 * len(entries) - 1)
        self.assertEqual([s[0] for s in attempts if len(s) == 1], entries)


class TestMegaBeamTrie(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not supported_arch():
            self.skipTest("Cooperative beam selection requires SM90, SM100 or SM120")

    def test_jit_workspace_layout(self) -> None:
        # Expose the actual host/device offsets without compiling GPU kernels
        # or adding any probes to the serving modules.
        from sglang.kernels.jit.utils import load_jit

        layout = load_jit(
            "test_beam_workspace",
            cuda_files=[
                "sampling/beam/params.cuh",
                str(Path(__file__).resolve().with_name("beam_layout.cuh")),
            ],
            cuda_wrappers=[
                ("records", "beam::check_constants"),
                ("trie", "beam::trie_workspace_size_u64"),
            ],
        )
        self.assertTrue(
            layout.records(
                MAX_INLINE_BEAM_GROUPS,
                THREADS_PER_CTA,
                RADIX_PASSES_PER_64_BITS,
                RADIX_BINS,
                MAX_WINNERS,
                RADIX_STATE_I32_COUNT,
            )
        )
        # D0 uses one full codebook per group. D1 and D2 share a layout
        # for both dense and CSR indices. Exercise even and odd candidate
        # capacities, including compact batches with multiple groups.
        for args, candidate_capacity in (
            ((9, 171, 8192, 31, True), 9 * 8192),
            ((1, 37, 256, 37, False), 37 * 39),
            ((3, 117, 8192, 5, False), 117 * 7),
            ((8, 2000, 256, 256, False), 2000 * 256),
        ):
            with self.subTest(trie=args):
                workspace_size_u64 = trie_workspace_size_u64(*args)
                scratch = torch.empty(
                    workspace_size_u64, dtype=torch.int64, device="cuda"
                )
                self.assertEqual(
                    layout.trie(scratch, *args, candidate_capacity), workspace_size_u64
                )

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
        self,
        codebook_size,
        widths,
        *,
        final=False,
        empty=False,
        vocab_size=_FIXTURE_VOCAB,
    ):
        # Include leaders outside this launch, in reverse group order.
        leaders = [11, 1, *range(10, 1, -1)][: len(widths)]
        token_start = 32000
        gen = torch.Generator(device="cuda").manual_seed(1219)
        mask = torch.zeros((1, codebook_size), device="cuda", dtype=torch.bool)
        if not empty:
            mask[:, 7::2] = True
        metadata = build_trie_metadata(codebook_size=codebook_size, child_masks=mask)
        self.assertIsNotNone(metadata)
        logits = torch.randn((12, vocab_size), device="cuda", generator=gen)
        self.assertTrue(prepare_trie_prefill(logits.device, vocab_size))
        parent_scores = torch.randn(len(widths), device="cuda", generator=gen)
        args = {
            "leader_rows": leaders,
            "beam_widths": widths,
            "depth": 0,
            "final": final,
            "codebook_size": codebook_size,
            "token_start": token_start,
            "child_masks": mask,
        }

        candidate = dict(
            **args,
            metadata=metadata,
            cum_logprobs=parent_scores.split(1),
            leader_logits=logits,
        )
        self.assertIsNone(
            try_select_trie(
                **dict(
                    candidate,
                    leader_logits=logits[
                        :, token_start : token_start + codebook_size
                    ].contiguous(),
                )
            )
        )
        self.assertIsNone(
            try_select_trie(
                **candidate,
                leader_tile_stats=parent_scores.new_empty((12, 1), dtype=torch.int64),
            )
        )
        # Reject an oversized cooperative grid before touching output buffers.
        with patch.object(mega_trie, "_trie_module") as lookup:
            lookup.return_value.capacity = len(widths) - 1
            self.assertIsNone(try_select_trie(**candidate))
            lookup.return_value.launch.assert_not_called()

        def compare(out):
            sid_logits = logits[
                :, token_start : token_start + codebook_size
            ].contiguous()
            lse = torch.cat([torch.logsumexp(x, dim=-1) for x in logits.split(1)])
            ref = reference_trie(
                **args,
                leader_logits=sid_logits,
                leader_normalizer=torch.nn.functional.pad(lse[:, None], (1, 0)),
                cum_logprobs=parent_scores,
                prefix_codes=parent_scores.new_empty(
                    (len(widths), 0), dtype=torch.int64
                ),
            )
            self._assert_selection(out, ref)

        compare(try_select_trie(**candidate))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = try_select_trie(**candidate)
        # Raw FP32 logits can differ by 1 ULP yet tie after subtracting logsumexp.
        # More ties than the rank buffer can hold force index refinement.
        logits.zero_()
        logits[:, token_start + 7] = 1.0
        logits[:, token_start + 9] = 1.0 + 2**-23
        graph.replay()
        compare(out)
        # A dead parent and a model-masked legal child have distinct fallback
        # behavior. W > C also duplicates the best code with a -inf score.
        logits[:, token_start + 7 : token_start + codebook_size : 4] = -torch.inf
        parent_scores[0] = -torch.inf
        graph.replay()
        compare(out)

    def test_module_cache_across_layouts_and_devices(self):
        from sglang.kernels.jit.utils import cache_once
        from sglang.kernels.ops.sampling.beam.mega import jit

        # These devices only exercise host dispatch. Avoid poisoning the live cache.
        for available in (False, True):
            module = Mock()
            capacity = module.capacity_1_false
            capacity.side_effect = (512, 640, 0, 640)
            with (
                patch.object(
                    jit, "_jit_selector", cache_once(jit._jit_selector.__wrapped__)
                ),
                patch.object(jit, "load_jit", return_value=module) as load,
            ):
                if not available:
                    load.side_effect = RuntimeError("no cached binary")
                for index in (0, 1):
                    dev = torch.device("cuda", index)
                    for depth, csr in ((0, False), (1, False), (2, False), (2, True)):
                        for table in (False, True):
                            kernel = jit.trie_kernel(dev, depth, csr, table)
                            if not available or (index and depth == 1 and not table):
                                self.assertIsNone(kernel)
                            else:
                                self.assertIsNotNone(kernel)
                                if depth == 1:
                                    self.assertIs(kernel.launch, module.run_1_false)
                                    self.assertEqual(
                                        kernel.capacity, 640 if table else 512
                                    )
                load.assert_called_once()
                self.assertEqual(len(load.call_args.kwargs["cuda_wrappers"]), 8)
                queries = [call(i, table) for i in (0, 1) for table in (False, True)]
                self.assertEqual(capacity.call_args_list, queries if available else [])

    def test_unavailable_jit_declines_before_launch(self):
        device = torch.device("cuda", torch.cuda.current_device())
        with (
            patch.object(mega_trie._trie_module, "modules", {}),
            patch.object(
                mega_trie._trie_module,
                "build",
                autospec=True,
                side_effect=RuntimeError("JIT failed"),
            ) as build,
        ):
            self.assertIsNone(mega_trie._trie_module(device, 2, False))
            self.assertIsNone(mega_trie._trie_module(device, 2, False))
            build.assert_called_once_with(device, 2, False, False)

    def test_cold_capture_does_not_cache_a_decline(self):
        device = torch.device("cuda", torch.cuda.current_device())
        with (
            patch.object(mega_trie._trie_module, "modules", {}),
            patch.object(mega_trie._trie_module, "build") as build,
            patch.object(torch.cuda, "is_current_stream_capturing") as capturing,
        ):
            capturing.return_value = True
            self.assertIsNone(mega_trie._trie_module(device, 2, False))
            build.assert_not_called()
            capturing.return_value = False
            actual = mega_trie._trie_module(device, 2, False)
            self.assertIs(actual, build.return_value)
            for depth, sparse in ((0, False), (1, False), (2, True)):
                self.assertIsNone(
                    mega_trie._trie_module(device, depth, sparse, prepared_only=True)
                )
            capturing.return_value = True
            self.assertIs(mega_trie._trie_module(device, 2, False), actual)
            build.assert_called_once_with(device, 2, False, False)

    def test_prepare_prefill(self):
        device = torch.device("cuda", torch.cuda.current_device())
        for size in (2047, 2**21 + 1):
            self.assertFalse(prepare_trie_prefill(device, size))
        state = torch.cuda.get_rng_state(device)
        self.assertTrue(prepare_trie_prefill(device, _FIXTURE_VOCAB))
        self.assertTrue(torch.equal(state, torch.cuda.get_rng_state(device)))

    def test_prefill_table_residency(self):
        # D0 merges one FP32 pair per CTA. A smaller table grid can change
        # the addition order, or reject a batch of wide groups outright.
        device = torch.device("cuda", torch.cuda.current_device())
        self.assertTrue(mega_trie.prepare_trie_selector(device, _FIXTURE_VOCAB))
        inline = mega_trie._trie_module(device, 0, False, prepared_only=True)
        table = mega_trie._trie_module(
            device, 0, False, use_beam_group_table=True, prepared_only=True
        )
        props = torch.cuda.get_device_properties(device)
        inline_ctas_per_sm = 5 if props.major == 12 else 4
        self.assertEqual(
            inline.capacity, inline_ctas_per_sm * props.multi_processor_count
        )
        self.assertEqual(table.capacity, 5 * props.multi_processor_count)

    def test_prefill_inline_and_table_bits(self):
        # At V=65536 both grids use 32 CTAs per row. Crossing the eight-group
        # boundary must keep the same FP32 reduction order, even on graph replay.
        device = torch.device("cuda", torch.cuda.current_device())
        self.assertTrue(prepare_trie_prefill(device, 65536))
        mask = (torch.arange(256, device=device) % 3 != 0)[None, :]
        metadata = build_trie_metadata(codebook_size=256, child_masks=mask)
        gen = torch.Generator(device=device).manual_seed(9022)
        logits = torch.randn((9, 65536), device=device, generator=gen)
        parent_scores = torch.randn(9, device=device, generator=gen)
        widths = [2, 31, 32, 33, 63, 64, 65, 1800, 41]

        def select(n):
            return try_select_trie(
                metadata=metadata,
                leader_logits=logits,
                leader_rows=range(n),
                cum_logprobs=parent_scores[:n],
                beam_widths=widths[:n],
                depth=0,
                final=False,
                codebook_size=256,
                token_start=17,
                child_masks=mask,
            )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            table = select(9)
        self.assertIsNotNone(table)
        for tied in (False, True):
            if tied:
                logits.zero_()
                logits[:, 18] = 1.0
                logits[:, 19] = 1.0 + 2**-23
            graph.replay()
            inline = select(8)
            self.assertIsNotNone(inline)
            for name in ("tokens", "parent_idx", "prefix_codes", "cum_logprobs"):
                x = getattr(inline, name)
                y = getattr(table, name)[: len(x)]
                self.assertTrue(
                    torch.equal(x.view(torch.uint8), y.view(torch.uint8)), name
                )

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
        codebook_size,
        *,
        sparse=False,
        subset=False,
        tiles=_FIXTURE_TILES,
        wide_parent=False,
        expect_decline=False,
    ):
        # K1 retains groups in other chunks and at other depths.
        # Neither the leaders nor the tails in this launch need be adjacent.
        total_beam_width = sum(widths)
        num_logit_rows = total_beam_width + 4 * int(subset)
        num_leaders = len(widths) + int(subset)
        leader_rows = []
        tail_starts = []
        tail = 0
        for i, beam_width in enumerate(widths):
            leader_rows.append(i + (int(subset) if i > 0 else 0))
            tail_starts.append(tail)
            tail += beam_width - 1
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
                torch.tensor(
                    [0, 31, 33, codebook_size * codebook_size - 1],
                    device=device,
                    dtype=torch.int32,
                ),
                torch.tensor([0, 0, 6, 10, 11], device=device, dtype=torch.int32),
                torch.tensor(
                    [2, 2, 7, 7, 7, 91, 91, 91, 122, 125, 3],
                    device=device,
                    dtype=torch.int16,
                ),
                6,
            )
            ab = torch.tensor(
                [31, 33, 32, 0, codebook_size * codebook_size - 1], device=device
            ).repeat((total_beam_width + 4) // 5)[:total_beam_width]
            prefix = torch.stack((ab // codebook_size, ab % codebook_size), dim=1)
        else:
            prefix = torch.randint(
                codebook_size, (total_beam_width, depth), device=device, generator=gen
            )
            mask = torch.zeros(
                (codebook_size**depth, codebook_size), dtype=torch.bool, device=device
            )
            mask[1:, 1:64:3] = True
            mask[2::2, 100:111] = True
            prefix[0].fill_(1)
            if wide_parent:
                # One more legal child than the 2,048-slot winner buffer.
                mask[1].zero_()
                mask[1, :4098:2] = True
        meta = build_trie_metadata(
            codebook_size=codebook_size, child_masks=mask, sparse_csr=csr
        )
        self.assertIsNotNone(meta)
        sid_logits = torch.randn(
            (num_logit_rows, codebook_size), device=device, generator=gen
        )
        parent_scores = torch.randn(total_beam_width, device=device, generator=gen)
        if wide_parent:
            # The last child wins. A single parent supplies the entire first beam.
            sid_logits[0, 4096] = 100
            parent_scores[1 : widths[0]] = -torch.inf
        pairs = torch.rand((num_logit_rows, tiles, 2), device=device, generator=gen)
        pairs[..., 1].mul_(127).add_(1)
        tile_stats = pairs.view(torch.int64).squeeze(-1)
        kv_pitch = max(8, len(widths))
        req_to_token = torch.arange(
            (total_beam_width + 3) * kv_pitch, device=device, dtype=torch.int32
        ).view(-1, kv_pitch)
        reference_req_to_token = req_to_token.clone()
        kv_rows = torch.randperm(total_beam_width, device=device, generator=gen) + 1
        args = {
            "leader_logits": sid_logits[:num_leaders],
            "tail_logits": sid_logits[num_leaders:],
            "leader_rows": leader_rows,
            "tail_starts": tail_starts,
            "beam_widths": widths,
            "prefix_codes": prefix,
            "cum_logprobs": parent_scores,
            "depth": depth,
            "final": final,
            "codebook_size": codebook_size,
            "token_start": 32000,
            "child_masks": mask,
            "sparse_csr": csr,
            "kv_rows": None if final else kv_rows,
            "kv_starts": None if final else list(range(len(widths))),
            "kv_len": 0 if final else 1,
        }
        self.assertTrue(prepare_trie_decode(device, final=final, sparse=sparse))
        candidate = dict(
            args,
            metadata=meta,
            prepared_only=True,
            leader_tile_stats=tile_stats[:num_leaders],
            tail_tile_stats=tile_stats[num_leaders:],
            req_to_token=None if final else req_to_token,
        )

        if expect_decline:
            with (
                patch.object(mega_trie, "_cta_group_offsets") as offsets,
                patch.object(mega_trie, "_launch_trie") as launch,
            ):
                self.assertIsNone(try_select_trie(**candidate))
                offsets.assert_not_called()
                launch.assert_not_called()
            self.assertTrue(torch.equal(req_to_token, reference_req_to_token))
            return

        def compare(out):
            self.assertIsNotNone(out)
            normalizer = merge_tile_stats(tile_stats)
            ref = reference_trie(
                **args,
                leader_normalizer=normalizer[:num_leaders],
                tail_normalizer=normalizer[num_leaders:],
                req_to_token=None if final else reference_req_to_token,
            )
            self._assert_selection(out, ref)
            self.assertTrue(torch.equal(req_to_token, reference_req_to_token))

        # The prepared index belongs to one catalog, even for identical shapes.
        if sparse:
            other = dict(candidate, sparse_csr=(*csr[:2], csr[2].clone(), csr[3]))
        else:
            other = dict(candidate, child_masks=mask.clone())
        self.assertIsNone(try_select_trie(**other))
        # Non-adjacent K1 views must fall back before modifying KV.
        self.assertIsNone(
            try_select_trie(
                **dict(candidate, tail_logits=sid_logits[num_leaders:].clone())
            )
        )
        self.assertIsNone(
            try_select_trie(
                **dict(candidate, tail_tile_stats=tile_stats[num_leaders:].clone())
            )
        )
        if len(widths) > 1:
            # Reject an out-of-range member of an otherwise valid bucket
            # before any group has written back its KV remap.
            invalid = [*tail_starts[:-1], num_logit_rows]
            self.assertIsNone(try_select_trie(**dict(candidate, tail_starts=invalid)))
        self.assertTrue(torch.equal(req_to_token, reference_req_to_token))
        compare(try_select_trie(**candidate))
        if len(widths) > 1:
            # Each group owns its frontier in the scheduler. Separate backing
            # allocations and a nonzero offset expose assumptions of contiguity.
            def pieces(packed_tensor):
                parts = []
                for piece in packed_tensor.split(widths):
                    storage = piece.new_zeros((len(piece) + 3, *piece.shape[1:]))
                    parts.append(storage[3:].copy_(piece))
                return parts

            candidate.update(
                prefix_codes=pieces(prefix),
                cum_logprobs=pieces(parent_scores),
                kv_rows=None if final else pieces(kv_rows),
            )
            invalid = candidate["prefix_codes"].copy()
            invalid[-1] = invalid[-1][1:]
            self.assertIsNone(try_select_trie(**dict(candidate, prefix_codes=invalid)))
            self.assertTrue(torch.equal(req_to_token, reference_req_to_token))
            compare(try_select_trie(**candidate))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = try_select_trie(**candidate)

        def replay():
            if len(widths) > 1:
                for dst, src in zip(
                    candidate["cum_logprobs"], parent_scores.split(widths), strict=True
                ):
                    dst.copy_(src)
            graph.replay()
            compare(out)

        # A new maximum in the last vocabulary tile must affect scores on replay.
        pairs[::2, -1, 0] = 20
        replay()

        if len(widths) > 1:
            # Only the first group needs extra radix passes on tied scores.
            # Independent barriers must tolerate different pass counts.
            parent_scores[: widths[0]].zero_()
            for rs in (slice(0, 1), slice(num_leaders, num_leaders + widths[0] - 1)):
                pairs[rs].zero_()
                pairs[rs, :, 1].fill_(1)
                sid_logits[rs].zero_()
            replay()
        # More than MAX_WINNERS exact ties force radix passes on the
        # parent ID and, for a wide parent, the child code.
        pairs.zero_()
        pairs[..., 1].fill_(1)
        sid_logits.zero_()
        parent_scores.zero_()
        replay()
        if wide_parent:
            # The highest code has a larger logit but still ties after FP32
            # normalization. The child-code radix cutoff must exclude it.
            sid_logits[0, 4096] = 2**-25
            replay()
            sid_logits[0, 4096] = 0
        # Verify fallback when all parents are dead and when legal children
        # are model-masked. These give distinct results for CSR and dense.
        sid_logits[:, 7] = -torch.inf
        parent_scores.fill_(-torch.inf)
        replay()
        parent_scores.zero_()
        sid_logits.fill_(-torch.inf)
        replay()
        # A fully masked parent has max = -inf. Its log probability must
        # stay -inf even when the row subtraction would produce NaN.
        pairs[leader_rows[0], :, 0] = -torch.inf
        pairs[leader_rows[0], :, 1] = 0
        sid_logits[tail_starts[0] + num_leaders].zero_()
        replay()

    def test_decode_tied_score_cutoff(self):
        # W=4, C=8. Only codes 2 and 7 are legal. A peak of 32 outside
        # the codebook makes both logits round to the same FP32 score.
        mask = torch.zeros((64, 8), device="cuda", dtype=torch.bool)
        mask[0, [2, 7]] = True
        metadata = build_trie_metadata(codebook_size=8, child_masks=mask)
        prefix = torch.zeros((4, 2), device="cuda", dtype=torch.long)
        token_start = 8

        def check(vocab, prior, parents, codes, scores):
            logits = vocab[:, token_start : token_start + 8].float().contiguous()
            stats = _tile_stats(vocab)
            out = try_select_trie(
                metadata=metadata,
                leader_logits=logits[:1],
                tail_logits=logits[1:],
                leader_tile_stats=stats[:1],
                tail_tile_stats=stats[1:],
                leader_rows=[0],
                tail_starts=[0],
                beam_widths=[4],
                prefix_codes=prefix,
                cum_logprobs=prior,
                depth=2,
                final=True,
                codebook_size=8,
                token_start=token_start,
                child_masks=mask,
            )
            self.assertIsNotNone(out)
            self.assertEqual(out.parent_idx.tolist(), parents)
            self.assertEqual((out.tokens - token_start).tolist(), codes)
            self.assertEqual(out.cum_logprobs.tolist(), scores)

        for dtype, low, delta in (
            (torch.float32, 1.0, 2**-23),
            (torch.bfloat16, 2**-14, 2**-21),
        ):
            with self.subTest(dtype=dtype):
                prior = torch.zeros(4, device="cuda")
                vocab = torch.full((4, 128), -torch.inf, device="cuda", dtype=dtype)
                vocab[:, 0] = 32
                sid = vocab[:, token_start : token_start + 8]
                sid[0, 2] = low
                sid[:2, 7] = low + delta
                score = low - 32
                # W-1, W and W+1 finite slots. Code 7 loses both the top
                # spot and the last spot to code 2 despite its higher logit.
                check(
                    vocab, prior, [0, 0, 1, 0], [2, 7, 7, 2], [score] * 3 + [-torch.inf]
                )
                sid[2, 2] = low
                check(vocab, prior, [0, 0, 1, 2], [2, 7, 7, 2], [score] * 4)
                sid[2, 7] = low + delta
                check(vocab, prior, [0, 0, 1, 2], [2, 7, 7, 2], [score] * 4)

                # All scores are -inf. Parent 0 ranks codes [0, 1, 2, 7].
                # Padding and masked children fall back to 2 at writeback.
                prior.fill_(-torch.inf)
                check(vocab, prior, [0] * 4, [2, 2, 2, 7], [-torch.inf] * 4)
                sid[0, 7] = -torch.inf
                check(vocab, prior, [0] * 4, [2] * 4, [-torch.inf] * 4)

    def test_sparse_padding_uses_codebook_width(self):
        # A CSR row with one legal but masked code has W fallback positions
        # in the original C-wide mask, even when its physical stride is 32.
        beam_width, codebook_size, token_start = 64, 256, 128
        vocab_logits = torch.zeros(
            (beam_width, 8192), dtype=torch.bfloat16, device="cuda"
        )
        vocab_logits[:, token_start + 7] = -torch.inf
        sid_logits = (
            vocab_logits[:, token_start : token_start + codebook_size]
            .float()
            .contiguous()
        )
        csr = (
            torch.tensor([0], device="cuda", dtype=torch.int32),
            torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            torch.tensor([7], device="cuda", dtype=torch.int16),
            1,
        )
        meta = build_trie_metadata(codebook_size=codebook_size, sparse_csr=csr)
        tile_stats = _tile_stats(vocab_logits)
        out = try_select_trie(
            metadata=meta,
            leader_logits=sid_logits[:1],
            tail_logits=sid_logits[1:],
            leader_tile_stats=tile_stats[:1],
            tail_tile_stats=tile_stats[1:],
            leader_rows=[0],
            tail_starts=[0],
            beam_widths=[beam_width],
            prefix_codes=torch.zeros((beam_width, 2), device="cuda", dtype=torch.long),
            cum_logprobs=torch.zeros(beam_width, device="cuda"),
            depth=2,
            final=True,
            codebook_size=codebook_size,
            token_start=token_start,
            sparse_csr=csr,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.tokens.tolist(), [token_start + 7] * beam_width)
        self.assertEqual(out.parent_idx.tolist(), [0] * beam_width)
        self.assertTrue(out.cum_logprobs.isneginf().all().item())

    def test_sparse_metadata_at_capacity(self):
        # Many duplicates must not hide the last valid child in a physical row.
        csr_entry_count = 16383
        csr = (
            torch.zeros(1, device="cuda", dtype=torch.int32),
            torch.tensor([0, csr_entry_count], device="cuda", dtype=torch.int32),
            torch.arange(65 - csr_entry_count, 65, device="cuda").clamp_min(0),
            csr_entry_count,
        )
        meta = build_trie_metadata(codebook_size=512, sparse_csr=csr)
        self.assertIsNotNone(meta)
        self.assertEqual(meta.children.tolist(), list(range(65)))
        self.assertIsNone(
            build_trie_metadata(
                codebook_size=512, sparse_csr=(*csr[:3], csr_entry_count + 1)
            )
        )

    def test_dense_d1_remap(self):
        self._check(1, [2000], 8192)
        self._check(1, [1800], 256)

    def test_dense_d2(self):
        self._check(2, [1800], 256)

    def test_batched_equal_widths(self):
        self._check(1, [64] * 8, 256)

    def test_decode_partial_row_groups(self):
        # Force two groups of eight rows and a partial group on each CTA.
        # Padding for parent zero competes with real children on tied replays.
        device = torch.device("cuda", torch.cuda.current_device())
        modules = mega_trie._trie_module.modules
        for depth, sparse in ((1, False), (2, False), (2, True)):
            with self.subTest(depth=depth, sparse=sparse):
                cache_key = (device, depth, sparse, False)
                kernel = mega_trie._trie_module(device, depth, sparse)
                self.assertIsNotNone(kernel)
                with patch.dict(modules, {cache_key: kernel._replace(capacity=2 * 13)}):
                    self._check(
                        depth, [239] * 2, 256, sparse=sparse, subset=True, tiles=257
                    )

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

    def test_decode_more_than_eight_beam_groups(self):
        widths = [64, 37, 51, 129, 255, 256, 257, 67, 65, 128, 513]
        self._check(1, widths, 256, subset=True)
        self._check(2, widths, 8192, sparse=True, subset=True)

    def test_cta_group_boundaries(self):
        # Missing even one CTA from the final CTA group would deadlock its barrier.
        for num_beam_groups in (4, 9, 32):
            widths = ([512, 1024, 2000] * 11)[:num_beam_groups]
            for cta_capacity in (num_beam_groups, 37, 528, 592):
                cta_offsets = mega_trie._cta_group_offsets(widths, cta_capacity)
                self.assertEqual(len(cta_offsets), num_beam_groups + 1)
                self.assertEqual((cta_offsets[0], cta_offsets[-1]), (0, cta_capacity))
                self.assertTrue(
                    all(
                        a < b
                        for a, b in zip(cta_offsets[:-1], cta_offsets[1:], strict=True)
                    )
                )
        self.assertEqual(mega_trie._cta_group_offsets([33, 257, 67], 3), [0, 1, 2, 3])
        # After reserving one CTA per group, distribute seven in a 1:2:4 ratio.
        self.assertEqual(
            list(mega_trie._cta_group_offsets([512, 1024, 2048], 10)), [0, 2, 5, 10]
        )

    def test_mixed_width_cta_budget(self):
        device = torch.device("cuda", torch.cuda.current_device())
        kernel = mega_trie._trie_module(device, 2, False, use_beam_group_table=True)
        for widths, target in (([32, 128], 192), ([64] * 9, kernel.capacity)):
            with (
                self.subTest(widths=widths),
                patch.object(
                    mega_trie, "_cta_group_offsets", wraps=mega_trie._cta_group_offsets
                ) as offsets,
            ):
                self._check(2, widths, 256)
                offsets.assert_called_with(widths, min(kernel.capacity, target))

    def test_device_table_decode_grid_limit(self):
        device = torch.device("cuda", torch.cuda.current_device())
        modules = mega_trie._trie_module.modules
        widths = [33, 257, 67, 65]
        for depth, sparse in ((1, False), (2, False), (2, True)):
            key = (device, depth, sparse, True)
            kernel = mega_trie._trie_module(
                device, depth, sparse, use_beam_group_table=True
            )
            with patch.dict(modules, {key: kernel._replace(capacity=3)}):
                for groups in (2, 3, 4):
                    with self.subTest(depth=depth, sparse=sparse, groups=groups):
                        self._check(
                            depth,
                            widths[:groups],
                            8192 if sparse else 256,
                            sparse=sparse,
                            subset=True,
                            expect_decline=groups > 3,
                        )

    def test_rectangular_grid_allows_more_groups_than_grid_x(self):
        device = torch.device("cuda", torch.cuda.current_device())
        modules = mega_trie._trie_module.modules
        # D0 table with G=9, X=8. Inline D1 with G=4, X=1.
        table = mega_trie._trie_module(device, 0, False, use_beam_group_table=True)
        inline = mega_trie._trie_module(device, 1, False)
        with patch.dict(
            modules, {(device, 0, False, True): table._replace(capacity=9 * 8)}
        ):
            self._check_root(256, [64] * 9, vocab_size=65536)
        with patch.dict(
            modules, {(device, 1, False, False): inline._replace(capacity=4)}
        ):
            self._check(1, [64] * 4, 256)

    def test_decode_ffi_checks_table_and_tiles(self):
        device = torch.device("cuda", torch.cuda.current_device())
        kernel = mega_trie._trie_module(device, 2, False, use_beam_group_table=True)
        key = (device, 2, False, True)
        modules = mega_trie._trie_module.modules

        def check_launch(logits, tile_stats, *args):
            # Intercept one real launch while the descriptor owners are alive.
            modules[key] = kernel
            table = args[-1]
            self.assertIsNotNone(table)
            for invalid in (
                None,
                tile_stats[:-1],
                tile_stats.float(),
                tile_stats.cpu(),
            ):
                with self.assertRaises(RuntimeError):
                    kernel.launch(logits, invalid, *args)
            with self.assertRaises(RuntimeError):
                kernel.launch(logits, tile_stats, *args[:-1], table.cpu())
            # A decode child code occupies 13 bits. Bypass Python admission.
            with self.assertRaisesRegex(RuntimeError, "codebook_size <= 8192"):
                kernel.launch(logits, tile_stats, *args[:-7], 8193, *args[-6:])
            # Bypass Python admission with G=4, X=3 and a full table.
            with self.assertRaisesRegex(RuntimeError, "at least one CTA per BeamGroup"):
                kernel.launch(logits, tile_stats, *args[:-3], 3, *args[-2:])
            return kernel.launch(logits, tile_stats, *args)

        with patch.dict(modules, {key: kernel._replace(launch=check_launch)}):
            self._check(2, [33, 257, 67, 65], 256)
            self.assertIs(modules[key], kernel)

    def test_uniform_decode_falls_back_to_table(self):
        device = torch.device("cuda", torch.cuda.current_device())
        inline_key = (device, 1, False, False)  # Dense D1, inline.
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
