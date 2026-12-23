"""Unit tests for the fork primitives: prompt alias, share-on-fork reparent,
orphan reclaim, and group-owned member-row release."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.beam_search.batch_tail import (
    append_beam_tail,
    num_beam_member_rows,
    strip_beam_tail,
)
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.fork import (
    StagedOrphans,
    collect_orphan_slots,
    free_member_rows,
    remap_kv_mapping,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _DenseModelConfig:
    hf_config = SimpleNamespace()
    model_path = ""
    vocab_size = 0
    revision = None
    is_draft_model = False


class TestRemapKvMapping(CustomTestCase):
    def setUp(self):
        # 3 rows x 10 positions; every row maps to its own distinct slots.
        self.req_to_token = torch.arange(30, dtype=torch.int64).reshape(3, 10)
        self.rows = torch.tensor([0, 1, 2], dtype=torch.int64)

    def test_rows_adopt_parent_slots(self):
        # Survivors 0 and 1 both descend from row 2; row 2 from row 0.
        parent_idx = torch.tensor([2, 2, 0], dtype=torch.int64)
        before = self.req_to_token.clone()

        old_map, new_map = remap_kv_mapping(
            self.req_to_token, self.rows, parent_idx, prefix_len=4, seq_len=7
        )

        # Each row's window now names its parent's slots; nothing outside
        # [4, 7) moved, and no KV data was touched (mapping-only reparent).
        for j, p in enumerate(parent_idx.tolist()):
            self.assertTrue(torch.equal(self.req_to_token[j, 4:7], before[p, 4:7]))
            self.assertTrue(torch.equal(self.req_to_token[j, :4], before[j, :4]))
            self.assertTrue(torch.equal(self.req_to_token[j, 7:], before[j, 7:]))
        self.assertTrue(torch.equal(old_map, before[self.rows, 4:7]))
        self.assertTrue(torch.equal(new_map, before[parent_idx, 4:7]))


class TestCollectOrphanSlots(CustomTestCase):
    def test_returns_slots_nobody_inherits(self):
        req_to_token = torch.arange(30, dtype=torch.int64).reshape(3, 10)
        rows = torch.tensor([0, 1, 2], dtype=torch.int64)
        # Row 1 is nobody's parent, so its window dies.
        parent_idx = torch.tensor([0, 2, 2], dtype=torch.int64)
        before = req_to_token.clone()

        old_map, new_map = remap_kv_mapping(
            req_to_token, rows, parent_idx, prefix_len=4, seq_len=7
        )
        orphans = collect_orphan_slots(old_map, new_map)

        self.assertEqual(sorted(orphans.tolist()), sorted(before[1, 4:7].tolist()))

    def test_no_orphans_when_every_row_survives(self):
        req_to_token = torch.arange(30, dtype=torch.int64).reshape(3, 10)
        rows = torch.tensor([0, 1, 2], dtype=torch.int64)
        parent_idx = torch.tensor([2, 0, 1], dtype=torch.int64)  # a permutation

        old_map, new_map = remap_kv_mapping(
            req_to_token, rows, parent_idx, prefix_len=4, seq_len=7
        )

        self.assertEqual(collect_orphan_slots(old_map, new_map).numel(), 0)


class _FakeReqToTokenPool:
    def __init__(self, req_to_token):
        self.req_to_token = req_to_token
        self.freed = []

    def free_rows(self, indices):
        self.freed.extend(indices)


class _FakeAllocator:
    # A pool built without unified memory has no KV storage of its own.
    storage = None

    def __init__(self):
        self.freed = []

    def free(self, slots):
        self.freed.extend(slots.tolist())


class _FakeStorage:
    """The KV storage calls `free_member_rows` makes, over the two recorders."""

    def __init__(self, pool, allocator):
        self.requests = pool
        self._allocator = allocator

    def free_tokens(self, ids):
        self._allocator.free(ids)

    def release_rows(self, rows):
        self.requests.free_rows(rows)


class _Leader(SimpleNamespace):
    """BeamGroup needs a weak-referenceable owner."""


class TestCompactRows(CustomTestCase):
    def setUp(self):
        group = self.group = BeamGroup(
            beam_width=4, max_new_tokens=3, device_history=True
        )
        group.prompt_len = 5
        group.first_decode_width = group.active_width = 2
        group.all_rows = torch.tensor([7, 2, 0, 5])
        group.member_rows = group.all_rows[1:]
        group.member_rows_cpu = group.member_rows.clone()
        self.leader = _Leader(beam_group=group, kv=ReqKvInfo())
        self.leader.kv.set_row_len(group.prompt_len)
        group.leader = self.leader
        self.table = torch.zeros(8, 7, dtype=torch.int64)
        # Only the first two rows own these slots. The rest are stale.
        self.table[group.all_rows, 5] = torch.tensor([40, 41, 77, 78])

    def test_mixed_tail_keeps_leader_only_entry(self):
        full = BeamGroup(beam_width=3, max_new_tokens=3)
        full.member_rows = torch.tensor([4, 6])
        full.member_rows_cpu = full.member_rows.clone()
        batch = SimpleNamespace(
            reqs=[
                self.leader,
                SimpleNamespace(beam_group=None),
                _Leader(beam_group=full),
            ],
            device=torch.device("cpu"),
            beam_tail=None,
            req_pool_indices=torch.tensor([7, 1, 3]),
            req_pool_indices_cpu=torch.tensor([7, 1, 3]),
            seq_lens=torch.tensor([5, 9, 8]),
            seq_lens_cpu=torch.tensor([5, 9, 8]),
            orig_seq_lens=torch.tensor([5, 9, 8]),
            input_ids=None,
        )
        for width, rows, lens in (
            (1, [7, 1, 3, 4, 6], [5, 9, 8, 8, 8]),
            (2, [7, 1, 3, 2, 4, 6], [5, 9, 8, 5, 8, 8]),
        ):
            self.group.first_decode_width = self.group.active_width = width
            append_beam_tail(batch)
            self.assertEqual(num_beam_member_rows(batch.reqs), len(rows) - 3)
            self.assertEqual(
                [e[1:] for e in batch.beam_tail.entries],
                [(0, 0, width - 1), (2, width - 1, width + 1)],
            )
            self.assertEqual(batch.req_pool_indices.tolist(), rows)
            self.assertEqual(batch.req_pool_indices_cpu.tolist(), rows)
            for seq in (batch.seq_lens, batch.seq_lens_cpu, batch.orig_seq_lens):
                self.assertEqual(seq.tolist(), lens)
            strip_beam_tail(batch)
            self.assertEqual(self.group.extra_uncached_tokens(), 0)

    def test_remap_reads_active_parents_before_overwriting_them(self):
        rows = self.group.all_rows
        old, new = remap_kv_mapping(
            self.table, rows, torch.tensor([1, 0, 1, 1]), 5, 6, active_width=2
        )
        self.assertEqual(self.table[rows, 5].tolist(), [41, 40, 41, 41])
        self.assertEqual(collect_orphan_slots(old, new).tolist(), [])
        self.assertEqual(old.tolist(), [[40], [41]])

    def test_cancel_before_expansion_releases_all_rows_but_only_live_kv(self):
        self.leader.kv.set_row_len(6)
        pool, allocator = _FakeReqToTokenPool(self.table), _FakeAllocator()
        storage = _FakeStorage(pool, allocator)
        free_member_rows(self.group, storage)
        free_member_rows(self.group, storage)
        self.assertCountEqual(allocator.freed, [40, 41])
        self.assertCountEqual(pool.freed, [2, 0, 5])
        self.assertEqual(self.leader.kv.kv_allocated_len, 5)
        self.assertEqual(self.group.num_member_rows, 0)
        self.assertEqual(self.group.extra_uncached_tokens(), 0)

    def test_held_kv_tracks_allocation_width_across_expansion(self):
        group = self.group
        self.assertEqual(group.decode_slot_budget(), 8)
        self.leader.kv.set_row_len(6)
        group.active_width = group.beam_width
        self.assertEqual(group.extra_uncached_tokens(), 1)
        # D3 allocates four slots before D2's deferred commit returns one.
        self.leader.kv.set_row_len(7)
        self.assertEqual(group.extra_uncached_tokens(), 4)
        group.slots_freed = 1
        self.assertEqual(group.extra_uncached_tokens(), 3)


class TestFreeMemberRows(CustomTestCase):
    def _make_group(self, req_to_token, allocated_len):
        leader = SimpleNamespace(
            kv=ReqKvInfo(
                kv_allocated_len=allocated_len, kv_committed_len=allocated_len
            ),
        )
        return SimpleNamespace(
            leader=leader,
            prompt_len=5,
            active_width=3,
            member_rows=torch.tensor([1, 2], dtype=torch.int64),
            member_rows_cpu=torch.tensor([1, 2], dtype=torch.int64),
            all_rows=torch.tensor([0, 1, 2], dtype=torch.int64),
        )

    def test_frees_suffix_slots_and_rows(self):
        req_to_token = torch.arange(36, dtype=torch.int64).reshape(3, 12)
        pool = _FakeReqToTokenPool(req_to_token)
        allocator = _FakeAllocator()
        group = self._make_group(req_to_token, allocated_len=8)

        leader = group.leader
        free_member_rows(group, _FakeStorage(pool, allocator))

        # The group owns the whole decode region [5, 8) across all its rows
        # (leader included) and frees it once.
        expected = req_to_token[0:3, 5:8].flatten().tolist()
        self.assertEqual(sorted(allocator.freed), sorted(expected))
        # Leader rewound to the prompt: its own release must not free the
        # decode region a second time.
        self.assertEqual(leader.kv.kv_allocated_len, 5)
        self.assertEqual(leader.kv.kv_committed_len, 5)
        self.assertEqual(sorted(pool.freed), [1, 2])
        self.assertIsNone(group.member_rows)
        self.assertIsNone(group.member_rows_cpu)
        self.assertIsNone(group.all_rows)

        # Idempotent: a second free is a no-op.
        free_member_rows(group, _FakeStorage(pool, allocator))
        self.assertEqual(sorted(pool.freed), [1, 2])

    def test_empty_suffix_frees_rows_only(self):
        # Dead leader right after spawn: allocated == prompt, no KV to free.
        req_to_token = torch.arange(36, dtype=torch.int64).reshape(3, 12)
        pool = _FakeReqToTokenPool(req_to_token)
        allocator = _FakeAllocator()
        group = self._make_group(req_to_token, allocated_len=5)

        free_member_rows(group, _FakeStorage(pool, allocator))

        self.assertEqual(allocator.freed, [])
        self.assertEqual(sorted(pool.freed), [1, 2])


class TestRetireReclaimsStagedOrphans(CustomTestCase):
    """Regression: aborting a group must not leak the orphan slots staged by the
    launch half, which no surviving row names."""

    @staticmethod
    def _make_coordinator(allocator):
        from sglang.srt.beam_search.coordinator import BeamCoordinator

        return BeamCoordinator(
            model_config=_DenseModelConfig,
            spec_algorithm=None,
            dllm_enabled=False,
            max_req_len=0,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=allocator,
            tree_cache=None,
            future_map=None,
        )

    def test_retract_abort_does_not_leak_staged_orphans(self):
        req_to_token = torch.arange(36, dtype=torch.int64).reshape(3, 12)
        rows = torch.tensor([0, 1, 2], dtype=torch.int64)
        # Row 1 is nobody's parent, so its window [5, 8) -- slots 17, 18, 19 --
        # is orphaned by the remap the launch half already applied.
        old_map, new_map = remap_kv_mapping(
            req_to_token,
            rows,
            torch.tensor([0, 2, 2], dtype=torch.int64),
            prefix_len=5,
            seq_len=8,
        )
        orphans = sorted(collect_orphan_slots(old_map, new_map).tolist())
        self.assertEqual(orphans, [17, 18, 19])

        pool = _FakeReqToTokenPool(req_to_token)
        allocator = _FakeAllocator()
        group = SimpleNamespace(
            leader=SimpleNamespace(
                kv=ReqKvInfo(kv_allocated_len=8, kv_committed_len=8),
            ),
            prompt_len=5,
            member_rows=torch.tensor([1, 2], dtype=torch.int64),
            member_rows_cpu=torch.tensor([1, 2], dtype=torch.int64),
            all_rows=rows,
            active_width=3,
            pending_orphans=[StagedOrphans(7, old_map, new_map)],
            slots_freed=0,
            retired=False,
            clear_staged=lambda: None,
        )

        # retract_decode's sequence: member rows released without the
        # coordinator, then the scheduler retires the group.
        free_member_rows(group, _FakeStorage(pool, allocator))
        by_rows = sorted(allocator.freed)
        self.assertEqual(by_rows, [5, 6, 7, 29, 30, 31])
        # The orphans are disjoint from what the rows still name, which is
        # exactly why free_member_rows alone leaks them.
        self.assertFalse(set(orphans) & set(by_rows))

        coordinator = self._make_coordinator(allocator)
        coordinator._num_live_groups = 1
        coordinator._retire_group(group)

        self.assertEqual(sorted(allocator.freed[len(by_rows) :]), orphans)
        self.assertEqual(group.slots_freed, len(orphans))
        self.assertEqual(group.pending_orphans, [])
        self.assertEqual(coordinator._num_live_groups, 0)

        # Retiring twice must not double-free or double-decrement.
        coordinator._retire_group(group)
        self.assertEqual(len(allocator.freed), len(by_rows) + len(orphans))
        self.assertEqual(coordinator._num_live_groups, 0)


if __name__ == "__main__":
    unittest.main()
