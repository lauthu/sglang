# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Batch/queue snapshots and pure scheduling decision rules for SID beam search."""

from __future__ import annotations

import msgspec


class RunningSidSnapshot(msgspec.Struct, frozen=True):
    has_sid: bool
    unsupported_mixed: bool
    num_sid_reqs: int
    active_rows: int
    finishing_rows: int
    max_prompt_len: int
    depth_hist: dict[int, int]


class WaitingHeadSnapshot(msgspec.Struct, frozen=True):
    has_waiting: bool
    has_chunked: bool
    head_rid: str | None
    head_wait_ms: float
    waiting_len: int
    head_beam_width: int


def inspect_running_sid(running_batch) -> RunningSidSnapshot:
    if (
        running_batch is None
        or running_batch.is_empty()
        or running_batch.is_prefill_only
    ):
        return RunningSidSnapshot(False, False, 0, 0, 0, 0, {})

    total_rows = 0
    finishing_next_rows = 0
    max_prompt_len = 0
    sid_groups = 0
    depth_hist: dict[int, int] = {}

    for req in running_batch.reqs:
        if req.finished():
            continue
        group = req.beam_group
        if group is None:
            return RunningSidSnapshot(False, True, len(running_batch.reqs), 0, 0, 0, {})
        if group.retired or group.launch_complete():
            continue
        if group.stop_token_ids.numel() > 0:
            return RunningSidSnapshot(False, True, len(running_batch.reqs), 0, 0, 0, {})
        rem_steps = group.max_new_tokens - group.num_generated
        if rem_steps <= 0:
            continue
        sid_groups += 1
        width = int(group.beam_width)
        total_rows += width
        if rem_steps == 1:
            finishing_next_rows += width
        prompt_len = int(group.prompt_len)
        if prompt_len > max_prompt_len:
            max_prompt_len = prompt_len
        depth_hist[rem_steps] = depth_hist.get(rem_steps, 0) + 1

    return RunningSidSnapshot(
        has_sid=sid_groups > 0,
        unsupported_mixed=False,
        num_sid_reqs=sid_groups,
        active_rows=total_rows,
        finishing_rows=finishing_next_rows,
        max_prompt_len=max_prompt_len,
        depth_hist=depth_hist,
    )


def inspect_waiting_head(
    *, chunked_req, waiting_queue, now: float
) -> WaitingHeadSnapshot:
    waiting_len = len(waiting_queue)
    if chunked_req is not None:
        entry = chunked_req.time_stats.wait_queue_entry_time
        wait_ms = max(0.0, (now - entry) * 1000.0) if entry > 0 else 0.0
        bw = (
            int(chunked_req.beam_group.beam_width)
            if chunked_req.beam_group is not None
            else 1
        )
        return WaitingHeadSnapshot(
            True, True, str(chunked_req.rid), wait_ms, waiting_len, bw
        )
    if waiting_len > 0:
        head = waiting_queue[0]
        max_wait_ms = 0.0
        for req in waiting_queue:
            entry = req.time_stats.wait_queue_entry_time
            if entry > 0:
                w = (now - entry) * 1000.0
                if w > max_wait_ms:
                    max_wait_ms = w
                    head = req
        bw = int(head.beam_group.beam_width) if head.beam_group is not None else 1
        return WaitingHeadSnapshot(
            True, False, str(head.rid), max(0.0, max_wait_ms), waiting_len, bw
        )
    return WaitingHeadSnapshot(False, False, None, 0.0, 0, 0)


def compute_capped_allocatable_reqs(
    *,
    native_res: int,
    beam_width: int,
    max_graph_rows: int,
    active_batch,
    admitted_reqs,
) -> int:
    active_rows = 0
    if active_batch is not None and not active_batch.is_empty():
        for r in active_batch.reqs:
            if r.finished():
                continue
            g = r.beam_group
            if g is None:
                active_rows += 1
            elif not g.retired and not g.launch_complete():
                active_rows += int(g.beam_width)

    admitted_other_rows = sum(
        int(r.beam_group.beam_width) if r.beam_group is not None else 1
        for r in admitted_reqs
    )
    # Scheduler compares `len(adder.can_run_list) >= get_num_allocatable_reqs(...)`
    # while passing `admitted_reqs=adder.can_run_list`.
    remaining_graph_rows = max(0, max_graph_rows - active_rows - admitted_other_rows)
    remaining_new_groups = remaining_graph_rows // int(beam_width)
    return min(native_res, len(admitted_reqs) + remaining_new_groups)


def reorder_waiting_aging_sjf(
    *, ordered: list, now: float, aging_tokens_per_ms: float
) -> list:
    def _score(req) -> float:
        rem_prefill = len(req.origin_input_ids) - int(req.prefix_len)
        entry = req.time_stats.wait_queue_entry_time
        waited_ms = max(0.0, (now - entry) * 1000.0) if entry > 0 else 0.0
        return float(rem_prefill) - aging_tokens_per_ms * waited_ms

    return sorted(ordered, key=_score)
