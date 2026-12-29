# SPDX-License-Identifier: Apache-2.0
"""Check vocabulary selection, EOS handling and KV updates against independent oracles."""

import unittest
import weakref
from collections.abc import Sequence
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.beam.tiles import num_tiles
from sglang.kernels.ops.sampling.beam import common
from sglang.kernels.ops.sampling.beam.common import (
    MAX_INLINE_REQUESTS,
    MAX_WINNERS,
    RADIX_BINS,
    RADIX_PASSES_PER_KEY,
    RADIX_STATE_INTS,
    RADIX_STATE_WORDS,
    THREADS_PER_CTA,
    BeamProjection,
    native_steps,
    supported_arch,
    trie_workspace_words,
    vocab_workspace_words,
)
from sglang.kernels.ops.sampling.beam.mega import vocab as mega_vocab
from sglang.kernels.ops.sampling.beam.mega.vocab import (
    prepare_native_decode,
    prepare_vocab_prefill,
    try_select_vocab,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.beam_selection import reference_vocab
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestVocabLaunchArguments(CustomTestCase):
    def test_table_rejects_before_launch(self):
        num_requests = MAX_INLINE_REQUESTS + 1
        args = dict(
            projection=BeamProjection(torch.empty(num_requests, 137), num_requests),
            cum_logprobs=torch.zeros(num_requests),
            beam_widths=[37] * num_requests,
            leader_rows=range(num_requests),
            first_step=True,
        )
        with (
            patch.object(mega_vocab, "_prepared_kernel") as lookup,
            patch.object(
                common, "upload_records", side_effect=torch.cuda.OutOfMemoryError
            ) as upload,
        ):
            module = lookup.return_value
            module.capacity = num_requests - 1
            self.assertIsNone(mega_vocab._select_vocab(**args))
            upload.assert_not_called()
            module.capacity = num_requests
            self.assertIsNone(mega_vocab._select_vocab(**args))
            upload.assert_called_once()
            module.launch.assert_not_called()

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

    def test_record_upload_survives_pinned_buffer_reuse(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA graph capture requires CUDA")
        # Capture only integer payloads. A stale host copy must be observable
        # without ever treating a corrupt descriptor as a device pointer.
        count = 97
        payload = torch.arange(count, dtype=torch.int64)
        params = payload.tolist()
        with torch.cuda.stream(torch.cuda.Stream()):
            warm = common.upload_records(params, "cuda")
            self.assertTrue(torch.equal(warm.cpu(), payload))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                records = common.upload_records(params, "cuda")
            for poison in (-2, -3):
                buffers = [
                    torch.empty(count, dtype=torch.int64, pin_memory=True).fill_(poison)
                    for _ in range(128)
                ]
                records.fill_(-1)
                graph.replay()
                self.assertTrue(torch.equal(records.cpu(), payload))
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

    def test_lazy_inputs_survive_until_launch(self):
        owners = []

        class LazyRows(Sequence):
            def __init__(self, rows):
                self.rows = rows

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, index):
                row = self.rows[index].clone()
                owners.append(weakref.ref(row))
                return row

        def launch(*args):
            self.assertEqual(len(owners), 4)
            self.assertTrue(all(owner() is not None for owner in owners))

        with patch.object(mega_vocab, "_prepared_kernel") as lookup:
            lookup.return_value.capacity = 1024
            lookup.return_value.launch.side_effect = launch
            mega_vocab._select_vocab(
                projection=BeamProjection(torch.empty(2, 137), 2),
                cum_logprobs=LazyRows(torch.zeros(2, 1)),
                stop_token_ids=LazyRows(torch.ones(2, 1, dtype=torch.int64)),
                beam_widths=[37, 37],
                leader_rows=[0, 1],
                first_step=True,
            )
            lookup.return_value.launch.assert_called_once()

    def test_inline_and_table_addresses(self):
        # Tensor slices give the expected byte addresses even though request
        # offsets are specified in elements. Both modes use the same records.
        for num_requests in (1, MAX_INLINE_REQUESTS, MAX_INLINE_REQUESTS + 1):
            width, vocab, pitch = 37, 137, 144
            total = num_requests * width
            logits = torch.empty(total, pitch)[:, :vocab]
            table = torch.empty(total, 19, dtype=torch.int32)
            cum = torch.empty(num_requests, width)
            rows = torch.empty(num_requests, width, dtype=torch.int64)
            stops = [
                torch.empty(0 if i % 2 else i + 1, dtype=torch.int64)
                for i in range(num_requests)
            ]
            # V=137 requires two tiles per parent. Requests with EOS need twice
            # as many candidates. Scratch offsets must follow both layouts.
            sizes = []
            for stop in stops:
                capacity = 128 * width * (2 if stop.numel() else 1)
                keys = capacity + MAX_WINNERS
                sizes.append(keys + width + 2 * RADIX_STATE_WORDS + (keys + 1) // 2)

            with (
                patch.object(mega_vocab, "_prepared_kernel") as lookup,
                patch.object(common, "upload_records") as upload,
            ):
                module = lookup.return_value
                module.capacity = 1024
                out = mega_vocab._select_vocab(
                    projection=BeamProjection(logits, num_requests),
                    cum_logprobs=tuple(cum),
                    beam_widths=[width] * num_requests,
                    leader_rows=range(num_requests),
                    tail_starts=[i * (width - 1) for i in range(num_requests)],
                    stop_token_ids=stops,
                    req_to_token=table,
                    kv_rows=tuple(rows),
                    kv_starts=list(range(2, num_requests + 2)),
                    kv_len=5,
                )
            self.assertIsNotNone(out)
            scratch = module.launch.call_args.args[7]
            self.assertEqual(scratch.shape, (sum(sizes),))
            self.assertEqual(scratch.dtype, torch.int64)
            expected = []
            for i in range(num_requests):
                expected.extend(
                    (
                        width,
                        i,
                        num_requests + i * (width - 1),
                        0 if i % 2 else stops[i].numel(),
                        0 if i % 2 else stops[i].data_ptr(),
                        cum[i].data_ptr(),
                        rows[i].data_ptr(),
                        table[0, i + 2 :].data_ptr(),
                        sum(sizes[:i]),
                        i * width,
                    )
                )
            if num_requests > MAX_INLINE_REQUESTS:
                upload.assert_called_once_with(expected, logits.device)
                words, records = [], upload.return_value
            else:
                upload.assert_not_called()
                words, records = expected, None
            module.launch.assert_called_once_with(
                logits,
                out.tokens,
                out.parent_idx,
                out.cum_logprobs,
                out.num_survivors,
                out.old_kv,
                out.new_kv,
                scratch,
                table.shape[1],
                num_requests,
                width,
                words,
                records,
            )


class TestMegaBeamVocab(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not supported_arch():
            self.skipTest("Cooperative selection requires SM90, SM100 or SM120")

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
                ("trie", "beam::trie_words"),
                ("vocab", "beam::vocab_words"),
            ],
        )
        self.assertTrue(
            layout.records(
                MAX_INLINE_REQUESTS,
                THREADS_PER_CTA,
                RADIX_PASSES_PER_KEY,
                RADIX_BINS,
                MAX_WINNERS,
                RADIX_STATE_INTS,
            )
        )
        # D0 uses one full codebook per request. D1 and D2 share a layout
        # for both dense and CSR indices. Exercise both parities of the raw
        # key count, including compact batches with multiple requests.
        for args, slots in (
            ((9, 171, 8192, 31, True), 9 * 8192),
            ((1, 37, 256, 37, False), 37 * 39),
            ((3, 117, 8192, 5, False), 117 * 7),
            ((8, 2000, 256, 256, False), 2000 * 256),
        ):
            with self.subTest(trie=args):
                words = trie_workspace_words(*args)
                scratch = torch.empty(words, dtype=torch.int64, device="cuda")
                self.assertEqual(layout.trie(scratch, *args, slots), words)

        # The slot counts are independent of the allocator. At V=32001,
        # 251 tiles per parent dominate for W candidates. For 2W candidates
        # the expanded 128-token tiles dominate instead.
        for vocab, width, target, first, slots in (
            (151936, 256, 512, True, 512 * 128),
            (16385, 512, 512, True, 129 * 128),
            (151936, 2, 2, True, 1187),
            (32001, 37, 37, False, 37 * 251),
            (32001, 37, 74, False, 74 * 128),
            (151936, 256, 256, False, 256 * 1187),
            (16384, 1024, 2048, False, 2048 * 128),
            (151936, 2048, 2048, False, 2048 * 1187),
        ):
            with self.subTest(vocab=vocab, width=width, target=target, first=first):
                steps = native_steps(vocab) if first else 0
                parents = 1 if first else width
                words = vocab_workspace_words(num_tiles(vocab), steps, parents, target)
                scratch = torch.empty(words, dtype=torch.int64, device="cuda")
                self.assertEqual(
                    layout.vocab(
                        scratch, vocab, width, target, first, slots, steps or parents
                    ),
                    words,
                )

    def _assert_equal(self, actual, expected):
        self.assertIsNotNone(actual)
        for name in type(expected).__struct_fields__:
            a, b = getattr(actual, name), getattr(expected, name)
            if isinstance(b, torch.Tensor):
                torch.testing.assert_close(
                    a, b, msg=name, rtol=0, atol=0, equal_nan=True
                )
            else:
                self.assertEqual(a, b, name)

    def _check_decode_graph(
        self,
        widths,
        stops,
        *,
        final=False,
        tied=False,
        subset=False,
        vocab=151936,
        dtype=torch.bfloat16,
        padded=False,
        kv_len=5,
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
        logits = torch.randn((rows, vocab), device="cuda", dtype=dtype, generator=gen)
        cum = -torch.rand(w, device="cuda", generator=gen)
        logits[:, 7] = 9
        logits[:, -1] = 8
        if padded:
            # Poison each physical gap. End the allocation at the last valid token.
            pitch = vocab + (-vocab % 64)
            backing = logits.new_full(((rows - 1) * pitch + vocab,), torch.inf)
            logits = backing.as_strided(logits.shape, (pitch, 1)).copy_(logits)
            logits[-1, -1] = 16
        if tied:
            # Only the first request's cutoff forces extra radix passes.
            logits[0].zero_()
            logits[leaders : leaders + widths[0] - 1].zero_()
            cum[: widths[0]].zero_()
        elif len(stops[0]) == 1:
            cum[0] = -torch.inf
        self.assertTrue(prepare_native_decode(logits.device, logits.dtype, vocab))
        kv_pitch = kv_len + 8
        table = torch.arange((w + 3) * kv_pitch, device="cuda", dtype=torch.int32).view(
            -1, kv_pitch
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
            "kv_len": kv_len,
        }
        expected = reference_vocab(**common, req_to_token=reference)
        args = dict(**common, req_to_token=table)
        bad_inputs = [
            dict(tail_starts=[-1] * len(widths)),
            dict(leader_rows=[*leader_rows[:-1], leaders]),
            dict(tail_logits=logits[leaders:].clone()),
            dict(tail_logits=None),
            dict(tail_starts=None),
        ]
        if not final:
            bad_inputs.append(dict(kv_starts=[9] * len(widths)))
        if padded and vocab % 16 == 0:
            # Even an aligned pointer can have an unsafe stride on the next row.
            bad = torch.nn.functional.pad(logits, (0, 1))[:, :vocab]
            bad_inputs.append(
                dict(leader_logits=bad[:leaders], tail_logits=bad[leaders:])
            )
        for invalid in bad_inputs:
            self.assertIsNone(try_select_vocab(**dict(args, **invalid)))
        if subset:
            # BeamGroup owns separate allocations. Check both admission and
            # graph replay without packing the inputs into a batch tensor.
            for key in ("cum_logprobs", "kv_rows"):
                args[key] = [piece.clone() for piece in args[key].split(widths)]
            malformed = args["cum_logprobs"].copy()
            malformed[-1] = malformed[-1][:-1]
            self.assertIsNone(try_select_vocab(**dict(args, cum_logprobs=malformed)))
        self.assertTrue(torch.equal(table, before))
        # The first successful decode must work inside a graph immediately
        # after startup, before any successful eager decode.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = try_select_vocab(**args)
        self.assertIsNotNone(actual)
        for _ in range(2):
            table.copy_(before)
            graph.replay()
            self.assertTrue(torch.equal(table, reference))
            self._assert_equal(actual, expected)
        return actual

    def _check_prefill(self, dtype, vocab, *, final=False):
        gen = torch.Generator(device="cuda").manual_seed(1218)
        logits = torch.randn((5, vocab), device="cuda", dtype=dtype, generator=gen)
        # A large prior makes distinct logits tie after normalization. Ranking
        # must still see the raw logits, including a winner in the last tile.
        logits[1, -1] = 9
        logits[1, 7] = 8
        logits[2].zero_()
        # The third request reaches its survivor cutoff inside the first warp.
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
        # Verify cold-start graph capture before eager selection.
        self.assertTrue(prepare_vocab_prefill(logits.device, dtype, vocab))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = try_select_vocab(**args)
        self.assertIsNotNone(actual)
        graph.replay()
        self._assert_equal(actual, expected)
        self._assert_equal(try_select_vocab(**args), expected)

    def test_descriptor_table(self):
        widths = list(range(33, 42))
        stops = [[7], [7, 31999], []] * 3
        self._check_decode_graph(widths, stops, subset=True, tied=True, vocab=32000)
        dtype, vocab = torch.bfloat16, 32000
        logits = torch.randn((len(widths), vocab), device="cuda", dtype=dtype)
        self.assertTrue(prepare_vocab_prefill(logits.device, dtype, vocab))
        args = dict(
            leader_logits=logits,
            leader_rows=list(reversed(range(len(widths)))),
            beam_widths=widths,
            cum_logprobs=torch.arange(len(widths), device="cuda", dtype=torch.float32),
            first_step=True,
            stop_token_ids=[
                torch.tensor(ids, dtype=torch.int64, device="cuda") for ids in stops
            ],
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = try_select_vocab(**args)
        for token in (7, vocab - 1):
            logits[:, token] = 10
            graph.replay()
            self._assert_equal(actual, reference_vocab(**args))

    def test_prefill_from_logits(self):
        device = torch.device("cuda")
        self.assertTrue(prepare_vocab_prefill(device, torch.float32, 16384))
        self.assertFalse(
            prepare_vocab_prefill(torch.device("cpu"), torch.float32, 16384)
        )
        self.assertFalse(prepare_vocab_prefill(device, torch.int32, 16384))
        # The installed reference uses a different reduction for smaller widths.
        self.assertFalse(prepare_vocab_prefill(device, torch.float32, 8192))
        # Same tile count, different last valid token. Both launches use the
        # same compiled selector and must index by logical vocabulary size.
        self._check_prefill(torch.float32, 151936)
        self._check_prefill(torch.float32, 151920)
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
        self.assertIsNone(try_select_vocab(**args))
        args["beam_widths"] = [256]
        self.assertIsNone(try_select_vocab(**args))
        backing = torch.zeros(16385, device="cuda")
        self.assertTrue(prepare_vocab_prefill(backing.device, backing.dtype, 16384))
        # A contiguous view can still start in the middle of a vector.
        args["leader_logits"] = backing[1:].view(1, -1)
        self.assertIsNone(try_select_vocab(**args))
        args["leader_logits"] = backing[:-1].view(1, -1)
        self.assertIsNotNone(try_select_vocab(**args))
        self.assertIsNone(try_select_vocab(**args, kv_len=1))

    def test_oom_only_retries_before_launch(self):
        from sglang.srt.beam_search.mega_selection import launch_mega_segments

        logits = torch.arange(32768, device="cuda", dtype=torch.float32).view(2, 16384)
        self.assertTrue(
            prepare_vocab_prefill(logits.device, logits.dtype, logits.size(1))
        )
        logits[1].neg_()
        priors = torch.zeros(2, device="cuda")
        attempts = []

        def run(entries):
            return try_select_vocab(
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

        with patch.object(mega_vocab, "_prepared_kernel") as lookup:
            lookup.return_value.capacity = 1024
            lookup.return_value.launch.side_effect = torch.cuda.OutOfMemoryError()
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                run([0, 1])

    def test_decode_projection_layouts(self):
        # Include projected rows whose pitch is aligned but logical tail is partial.
        for dtype, vocab, padded, final in (
            (torch.bfloat16, 32000, False, False),
            (torch.float32, 32001, False, True),
            (torch.bfloat16, 151936, False, False),
            (torch.bfloat16, 151920, True, False),
            (torch.bfloat16, 32008, True, False),
            (torch.bfloat16, 16385, True, False),
            (torch.float32, 32016, True, True),
        ):
            with self.subTest(dtype=dtype, vocab=vocab):
                self._check_decode_graph(
                    [64],
                    [[0, vocab - 1]],
                    dtype=dtype,
                    vocab=vocab,
                    padded=padded,
                    final=final,
                )

    def test_native_mixed_width_graph_and_kv(self):
        # Only the first request has tied logits. The second finishes EOS.
        for widths in ([33, 64], [33, 64, 40, 56, 35, 36, 37, 38]):
            with self.subTest(widths=widths):
                stops = [[] for _ in widths]
                stops[1] = [7]
                self._check_decode_graph(
                    widths,
                    stops,
                    dtype=torch.float32,
                    vocab=32001,
                    padded=True,
                    tied=True,
                )

    def test_replay_swaps_radix_depth(self):
        from sglang.srt.beam_search.coordinator import _rows_topk_logprobs
        from sglang.srt.beam_search.joint_select import joint_select, select_final_topk

        w, vocab = 64, 32001
        x = torch.zeros((2 * w, vocab), device="cuda")
        prior = x.new_zeros(2 * w)
        eos = torch.tensor([vocab - 1], device=x.device)
        self.assertTrue(prepare_native_decode(x.device, x.dtype, vocab))
        for final in (False, True):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = try_select_vocab(
                    leader_logits=x[:2],
                    tail_logits=x[2:],
                    leader_rows=[0, 1],
                    tail_starts=[0, w - 1],
                    beam_widths=[w, w],
                    cum_logprobs=prior,
                    stop_token_ids=[eos, eos],
                    final=final,
                )
            self.assertIsNotNone(got)
            # Swap the request overflowing the histogram on each replay.
            for deep in (0, 1, 0, 1):
                x[:2].zero_()
                x[1 - deep, -w:] = torch.linspace(0.25, 0.5, w, device=x.device)
                prior.zero_()
                prior[(1 - deep) * w] = 10
                graph.replay()
                for i in range(2):
                    rows = slice(i * w, (i + 1) * w)
                    tail = 2 + i * (w - 1)
                    lp, ids = _rows_topk_logprobs(
                        (x[i : i + 1], x[tail : tail + w - 1]),
                        2 * w,
                        use_row_logsumexp_kernel=True,
                    )
                    if final:
                        ref = select_final_topk(prior[rows], lp, ids, w)
                        tokens, scores = ref.tokens, ref.cum_logprobs
                    else:
                        ref = joint_select(prior[rows], lp, ids, eos, w)
                        tokens, scores = ref.next_tokens, ref.new_cum_logprobs
                        self.assertTrue(
                            torch.equal(
                                got.fin_tokens[2 * i * w : 2 * (i + 1) * w],
                                ref.fin_tokens,
                            )
                        )
                        self.assertTrue(
                            torch.equal(got.num_finished[i], ref.num_finished)
                        )
                    self.assertTrue(torch.equal(got.tokens[rows], tokens))
                    self.assertTrue(torch.equal(got.parent_idx[rows], ref.parent_idx))
                    self.assertTrue(torch.equal(got.cum_logprobs[rows], scores))

    def test_decode_rejects_unsupported_widths(self):
        logits = torch.zeros((2049, 16384), dtype=torch.bfloat16, device="cuda")
        self.assertTrue(prepare_native_decode(logits.device, logits.dtype, 16384))
        for width, stops in ((32, []), (2049, []), (1025, [7])):
            self.assertIsNone(
                try_select_vocab(
                    leader_logits=logits[:1],
                    tail_logits=logits[1:width],
                    leader_rows=[0],
                    tail_starts=[0],
                    beam_widths=[width],
                    cum_logprobs=torch.zeros(width, device="cuda"),
                    stop_token_ids=[
                        torch.tensor(stops, dtype=torch.int64, device="cuda")
                    ],
                )
            )

    def test_decode_full_candidate_capacity(self):
        # Each request needs 2048 candidates. Only the first doubles its width
        # for EOS, even though both requests share the same output buffers.
        self._check_decode_graph([1024, 2048], [[7], []], vocab=16384)
        # The final step ignores stops even when 2W would overflow.
        self._check_decode_graph(
            [1025], [[7]], final=True, dtype=torch.float32, vocab=16384
        )

    def test_decode_dynamic_vocabulary(self):
        # EOS expands 2W tiles. At T=250 the token keys outgrow the tile keys.
        self._check_decode_graph([33, 37], [[7, 31999], []], vocab=32000, subset=True)
        # Non-padded flat indices and bounds on the last tile.
        self._check_decode_graph([37], [[7, 32768]], vocab=32769)
        self._check_decode_graph([37, 33], [[], [7, 8192]], vocab=8193, tied=True)

    def test_decode_eos_crosses_warp_and_cta_boundaries(self):
        # W-1 stop tokens precede the W-th survivor in the second 256 ranks.
        self._check_decode_graph([256], [[7]])
        # Exercise the full survivor window and the longest allowed KV remap.
        self._check_decode_graph([1024], [[7]], vocab=8193, kv_len=256)

    def test_decode_no_survivors_pads_from_first_parent(self):
        # Every padded slot must copy the last partial warp of KV entries too.
        got = self._check_decode_graph([37], [[7, 151935]], kv_len=33)
        self.assertEqual(got.num_survivors.item(), 0)
        self.assertEqual(got.num_finished.item(), 74)

    def test_decode_ignored_eos_and_tie_order(self):
        self._check_decode_graph([64], [[]], tied=True)

    def test_decode_winner_warp_kv(self):
        # Ties make every winner in the first request reuse the same parent.
        # The second request has a nonzero offset and a different KV start.
        for kv_len in (33, 256):
            with self.subTest(kv_len=kv_len):
                self._check_decode_graph(
                    [256, 37], [[], []], vocab=16384, tied=True, kv_len=kv_len
                )
        # A stop in just one request routes both through the survivor counts.
        self._check_decode_graph([33, 37], [[], [7]], vocab=16384, kv_len=32)

    def test_decode_final_step_ignores_stops_and_preserves_kv(self):
        self._check_decode_graph([256], [[7, 151935]], final=True)

    def test_decode_mixed_widths_stop_sets_and_nonconsecutive_rows(self):
        self._check_decode_graph(
            [64, 37, 33],
            [[], [7, 151935], [7]],
            tied=True,
            subset=True,
        )

    def test_decode_eight_requests(self):
        self._check_decode_graph([33] * 8, [[]] * 8, tied=True)

    def test_decode_batched_final_preserves_kv(self):
        self._check_decode_graph([43, 37], [[7], []], final=True, subset=True)


if __name__ == "__main__":
    unittest.main()
