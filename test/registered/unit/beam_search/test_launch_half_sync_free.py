import unittest
from itertools import product
from types import SimpleNamespace

import torch

from sglang.srt.beam_search.batch_tail import append_beam_tail
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.selection_cuda_graph import (
    TrieSelectionGraphCache,
    _selection_layout,
)
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

TOKEN_START = 1000
CODEBOOK = 16
BEAM = 8
PROMPT_LEN = 5
NUM_GROUPS = 2
VOCAB = TOKEN_START + 3 * CODEBOOK + 7


class _Req(SimpleNamespace):
    """Weak-referenceable, as BeamGroup holds a real Req."""


class _ReqToTokenPool:
    def __init__(self):
        self.device = torch.device("cuda")
        self.req_to_token = torch.arange(
            64 * 32, dtype=torch.int32, device="cuda"
        ).view(64, 32)
        self._next_row = NUM_GROUPS

    def alloc_rows(self, n):
        rows = list(range(self._next_row, self._next_row + n))
        self._next_row += n
        return rows

    def available_size(self):
        return 64 - self._next_row


class _Storage:
    def __init__(self, pool):
        self.take_rows = pool.alloc_rows


class _DenseModelConfig:
    hf_config = SimpleNamespace()
    model_path = ""
    vocab_size = 0
    revision = None
    is_draft_model = False


class _FutureMap:
    def __init__(self):
        self.tokens = torch.zeros(64, dtype=torch.int64, device="cuda")

    def stash(self, rows, payload):
        self.tokens[rows] = payload.bonus_tokens


def _trie(roots, device="cuda"):
    def full(*shape):
        return torch.ones(shape, dtype=torch.bool, device=device)

    return BeamTrieConstraint(
        config=TrieOutputHeadConfig(
            tensor_path="",
            token_start=TOKEN_START,
            codebook_size=CODEBOOK,
            num_codebooks=3,
        ),
        root_mask=torch.arange(CODEBOOK, device=device) < roots,
        level1_masks=full(CODEBOOK, CODEBOOK),
        level2_masks=full(CODEBOOK * CODEBOOK, CODEBOOK),
        level2_sparse=None,
        level_cardinalities=(roots, roots * CODEBOOK, roots * CODEBOOK**2),
    )


def _setup(trie, cache=None, *, compact_frontier):
    pool = _ReqToTokenPool()
    with envs.SGLANG_ENABLE_BEAM_TRIE_FRONTIER_COMPACTION.override(compact_frontier):
        coordinator = BeamCoordinator(
            model_config=_DenseModelConfig,
            spec_algorithm=None,
            dllm_enabled=False,
            max_req_len=0,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=SimpleNamespace(storage=_Storage(pool)),
            tree_cache=None,
            future_map=_FutureMap(),
            trie_constraint=trie,
            _trie_selection_graph_cache=cache,
        )
    reqs = []
    for row in range(NUM_GROUPS):
        group = BeamGroup(
            beam_width=BEAM, max_new_tokens=3, device="cuda", device_history=True
        )
        if trie is not None:
            group.trie_prefix_codes = torch.empty(
                (1, 0), dtype=torch.int64, device="cuda"
            )
        group.prompt_len = PROMPT_LEN
        req = _Req(
            beam_group=group,
            kv=ReqKvInfo(
                req_pool_idx=row,
                kv_committed_len=PROMPT_LEN,
                kv_allocated_len=PROMPT_LEN,
            ),
            output_ids=[],
        )
        group.leader = req
        reqs.append(req)
    return coordinator, reqs


def _forward(mode, rows, width, with_normalizer):
    generator = torch.Generator(device="cuda").manual_seed(rows + width)
    logits = torch.randn((rows, width), generator=generator, device="cuda")
    output = LogitsProcessorOutput(next_token_logits=logits.to(torch.bfloat16))
    if with_normalizer:
        output.beam_normalizer = torch.randn(
            (rows, 2), generator=generator, device="cuda"
        ).abs()
    forward_batch = SimpleNamespace(
        forward_mode=mode, positions=torch.zeros(rows, device="cuda")
    )
    return output, forward_batch


def _run_request_steps(coordinator, reqs):
    with_trie = coordinator.trie_constraint is not None
    batch = SimpleNamespace(beam_tail=None, forward_mode=ForwardMode.EXTEND, reqs=reqs)
    output, forward_batch = _forward(ForwardMode.EXTEND, NUM_GROUPS, VOCAB, False)
    capture_pre_sample_logits(batch, forward_batch, output)
    for pos, req in enumerate(reqs):
        coordinator.select_leader_prefill(req, pos, output, tick=0)

    for tick in (1, 2):
        for req in reqs:
            req.kv.kv_committed_len = PROMPT_LEN + tick
        seq_lens = torch.full((NUM_GROUPS,), PROMPT_LEN + tick, device="cuda")
        batch = SimpleNamespace(
            beam_tail=None,
            device=torch.device("cuda"),
            req_pool_indices=torch.arange(NUM_GROUPS, device="cuda"),
            req_pool_indices_cpu=torch.arange(NUM_GROUPS),
            seq_lens=seq_lens,
            seq_lens_cpu=torch.full((NUM_GROUPS,), PROMPT_LEN + tick),
            orig_seq_lens=seq_lens,
            forward_mode=ForwardMode.DECODE,
            reqs=reqs,
            forward_iter=tick,
        )
        append_beam_tail(batch)
        # The trie head hands the selection codebook logits and their normalizer.
        output, forward_batch = _forward(
            ForwardMode.DECODE,
            len(batch.req_pool_indices),
            CODEBOOK if with_trie else VOCAB,
            with_trie,
        )
        capture_pre_sample_logits(batch, forward_batch, output)
        coordinator.select_and_relay_decode(batch, output)


class TestSelectionLayout(CustomTestCase):
    def test_only_d2_can_replay_a_short_frontier(self):
        trie = _trie(4, "cpu")

        def key(rows, depth=1, width=BEAM, constraint=trie):
            group = BeamGroup(beam_width=width, max_new_tokens=3, device_history=True)
            group.num_generated = depth
            group.active_width = rows
            group.trie_prefix_codes = torch.empty(rows, depth, dtype=torch.int64)
            group.frontier_cum_logprobs = torch.empty(rows)
            pieces = [torch.empty(n, CODEBOOK) for n in (1, rows - 1)]
            norms = [torch.empty(n, 2) for n in (1, rows - 1)]
            return _selection_layout(constraint, group, pieces, norms)

        compact = key(4)
        self.assertIsNotNone(compact)
        self.assertNotEqual(compact, key(4, width=BEAM + 1))
        self.assertNotEqual(compact, key(4, constraint=_trie(4, "cpu")))
        self.assertIsNotNone(key(1, constraint=_trie(1, "cpu")))
        self.assertIsNone(key(BEAM + 1))
        self.assertIsNone(key(4, depth=2))
        self.assertIsNotNone(key(BEAM, depth=2))

    def test_misaligned_frontier_and_head_rows_fall_back(self):
        trie = _trie(4, "cpu")
        group = BeamGroup(beam_width=BEAM, max_new_tokens=3, device_history=True)
        group.num_generated = 1
        group.frontier_cum_logprobs = torch.zeros(4)
        pieces = [torch.empty(n, CODEBOOK) for n in (1, 3)]
        norms = [torch.empty(n, 2) for n in (1, 3)]
        self.assertIsNone(_selection_layout(trie, group, pieces, norms))
        group.trie_prefix_codes = torch.zeros(4, 1, dtype=torch.int64)
        # Consistent tensors with stale group metadata must not replay.
        self.assertIsNone(_selection_layout(trie, group, pieces, norms))
        group.active_width = 4
        self.assertIsNotNone(_selection_layout(trie, group, pieces, norms))
        for invalid in (None, norms[:1], [norms[0], norms[1][:1]]):
            self.assertIsNone(_selection_layout(trie, group, pieces, invalid))
        group.frontier_cum_logprobs = torch.zeros(BEAM)
        self.assertIsNone(_selection_layout(trie, group, pieces, norms))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestBeamLaunchHalf(CustomTestCase):
    def test_beam_launch_half_never_syncs_the_host(self):
        """Capture, selection, spawn, KV remap and relay issue no host sync."""
        for compact, roots, replay in (
            (False, CODEBOOK, False),
            (True, 4, False),
            (True, 4, True),
            (True, 1, True),
        ):
            with self.subTest(compact_frontier=compact, roots=roots, replay=replay):
                trie = _trie(roots)
                cache = TrieSelectionGraphCache() if replay else None
                _run_request_steps(*_setup(trie, cache, compact_frontier=compact))
                torch.cuda.synchronize()
                coordinator, reqs = _setup(trie, cache, compact_frontier=compact)
                previous = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    _run_request_steps(coordinator, reqs)
                finally:
                    torch.cuda.set_sync_debug_mode(previous)
                for req in reqs:
                    group = req.beam_group
                    self.assertEqual(group.num_generated, 3)
                    self.assertEqual(len(group._pending_steps), 3)
                    self.assertEqual(group.active_width, BEAM)
                if replay:
                    self.assertEqual(cache.captures, 2)
                    self.assertEqual(cache.replays, 2 * NUM_GROUPS * cache.captures)

    def test_compact_graph_refreshes_inputs_and_preserves_prior_selection(self):
        """Change real D1 rankings and D2 scores while replaying one shape."""
        cache = TrieSelectionGraphCache()

        def select(trie, reverse, replay):
            coordinator, reqs = _setup(trie, compact_frontier=replay)
            batch = SimpleNamespace(
                beam_tail=None, forward_mode=ForwardMode.EXTEND, reqs=reqs
            )
            output, fwd = _forward(ForwardMode.EXTEND, NUM_GROUPS, VOCAB, False)
            logits = output.next_token_logits.zero_()
            roots = trie.level_cardinalities[0]
            logits[:, TOKEN_START : TOKEN_START + roots] = torch.arange(
                roots, device="cuda"
            ) * (-2 if reverse else 1)
            capture_pre_sample_logits(batch, fwd, output)
            coordinator.select_leader_prefill(reqs[0], 0, output, tick=0)
            group = reqs[0].beam_group
            rows = group.trie_prefix_codes.shape[0]
            self.assertEqual(rows, roots if replay else BEAM)
            pieces = [torch.zeros(n, CODEBOOK, device="cuda") for n in (1, rows - 1)]
            norms = [torch.zeros(n, 2, device="cuda") for n in (1, rows - 1)]
            if reverse:
                pieces[1][:, 1] = 5
                norms[0][:, 0] = 10
                norms[1][:, 1] = 3
            if replay:
                self.assertIsNotNone(cache.select(coordinator, group, pieces, norms, 1))
            else:
                values, tokens = coordinator.group_topk_logprobs(group, pieces, norms)
                coordinator.select_group(group, values, tokens, 1)
            sel = group.last_staged_selection()
            return (
                sel.next_tokens,
                sel.parent_idx,
                sel.new_cum_logprobs,
                group.trie_prefix_codes,
            )

        trie = _trie(4)
        saved = [
            (select(trie, reverse, True), select(trie, reverse, False))
            for reverse in (False, True)
        ]
        self.assertEqual((cache.captures, cache.replays), (1, 2))
        # A different mask with identical layouts must not reuse the first graph.
        other = _trie(4)
        other.level1_masks[:, 1::2] = False
        saved.append((select(other, True, True), select(other, True, False)))
        self.assertEqual((cache.captures, cache.replays), (2, 3))
        single = _trie(1)
        saved.append((select(single, False, True), select(single, False, False)))
        self.assertEqual((cache.captures, cache.replays), (3, 4))
        for actual, expected in saved:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_selection_without_a_trie_never_syncs_the_host(self):
        """Selection from whole-vocabulary logits issues no host sync, on the
        default path and with the fast selection."""
        for compact, use_fast_selection in product((False, True), repeat=2):
            with self.subTest(
                compact_frontier=compact, use_fast_selection=use_fast_selection
            ):
                with envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(
                    use_fast_selection
                ):
                    # The first call compiles the kernel.
                    _run_request_steps(*_setup(trie=None, compact_frontier=compact))
                    torch.cuda.synchronize()
                    coordinator, reqs = _setup(trie=None, compact_frontier=compact)
                previous = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    _run_request_steps(coordinator, reqs)
                finally:
                    torch.cuda.set_sync_debug_mode(previous)
                for req in reqs:
                    self.assertEqual(req.beam_group.num_generated, 3)
                    self.assertEqual(req.beam_group.first_decode_width, BEAM)


if __name__ == "__main__":
    unittest.main()
