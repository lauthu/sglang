# SPDX-License-Identifier: Apache-2.0
"""Small scheduler fixtures for CPU pruning and CUDA selection tests."""

from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.model_executor.forward_mode import ForwardMode


class _Leader(SimpleNamespace):
    """BeamGroup stores a weak reference to its leader."""

    is_retracted = False

    def finished(self):
        return False


def beam_leader(row, width, prompt_len, *, depth=0, device="cpu", trie=False):
    group = BeamGroup(
        beam_width=width, max_new_tokens=3, device=device, device_history=trie
    )
    group.prompt_len = prompt_len
    group.num_generated = depth
    length = prompt_len + depth
    kv = ReqKvInfo(req_pool_idx=row, kv_committed_len=length, kv_allocated_len=length)
    req = _Leader(beam_group=group, kv=kv, output_ids=[])
    group.leader = req
    return req


def beam_batch(reqs, tick, *, prefill=False):
    entries, start = [], 0
    if not prefill:
        for i, req in enumerate(reqs):
            group = req.beam_group
            end = start + group.beam_width - 1
            entries.append(BeamTailEntry(group, i, start, end))
            start = end
    return SimpleNamespace(
        reqs=reqs,
        beam_tail=None if prefill else BeamTail(len(reqs), entries),
        forward_mode=ForwardMode.EXTEND if prefill else ForwardMode.DECODE,
        forward_iter=tick,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
    )


def beam_coordinator(pool, *, vocab=0, trie=None, future_map=None):
    """Run real selector setup, replacing only catalog discovery and I/O."""
    config = trie.config if trie is not None else None
    with (
        patch(
            "sglang.srt.beam_search.coordinator.get_beam_trie_config",
            return_value=config,
        ),
        patch.object(BeamTrieConstraint, "load", return_value=trie),
    ):
        return BeamCoordinator(
            model_config=SimpleNamespace(vocab_size=vocab),
            spec_algorithm=None,
            dllm_enabled=False,
            max_req_len=0,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=SimpleNamespace(storage=pool),
            tree_cache=None,
            future_map=future_map,
        )
