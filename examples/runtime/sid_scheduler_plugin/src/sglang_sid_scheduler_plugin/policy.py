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
    # Check both chunked_req AND waiting_queue so an urgent waiting short request
    # or an aged waiter is always visible even while a long prefill is mid-chunk!
    best_req = chunked_req
    max_wait_ms = 0.0
    if chunked_req is not None:
        entry = chunked_req.time_stats.wait_queue_entry_time
        if entry > 0:
            max_wait_ms = max(0.0, (now - entry) * 1000.0)
    for req in waiting_queue:
        entry = req.time_stats.wait_queue_entry_time
        if entry > 0:
            w = max(0.0, (now - entry) * 1000.0)
            if best_req is None or w > max_wait_ms:
                max_wait_ms = w
                best_req = req
    if best_req is not None:
        bw = (
            int(best_req.beam_group.beam_width)
            if best_req.beam_group is not None
            else 1
        )
        return WaitingHeadSnapshot(
            True,
            chunked_req is not None,
            str(best_req.rid),
            max_wait_ms,
            waiting_len,
            bw,
        )
    if waiting_len > 0:
        head = waiting_queue[0]
        bw = int(head.beam_group.beam_width) if head.beam_group is not None else 1
        return WaitingHeadSnapshot(True, False, str(head.rid), 0.0, waiting_len, bw)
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


def aging_sjf_score(*, req, now: float, aging_tokens_per_ms: float) -> float:
    rem_prefill = len(req.origin_input_ids) - int(req.prefix_len)
    entry = req.time_stats.wait_queue_entry_time
    waited_ms = max(0.0, (now - entry) * 1000.0) if entry > 0 else 0.0
    return float(rem_prefill) - aging_tokens_per_ms * waited_ms


def reorder_waiting_aging_sjf(
    *, ordered: list, now: float, aging_tokens_per_ms: float
) -> list:
    return sorted(
        ordered,
        key=lambda req: aging_sjf_score(
            req=req, now=now, aging_tokens_per_ms=aging_tokens_per_ms
        ),
    )


def compute_sid_adaptive_chunk_size(
    *,
    running_sid: RunningSidSnapshot,
    chunked_req,
    waiting_queue,
    contention_chunk_tokens: int,
    short_prompt_max_tokens: int,
    max_graph_rows: int,
    page_size: int,
) -> int | None:
    """Return dynamic `chunked_prefill_size` under contention, or None when idle.

    - Idle (`!running_sid.has_sid` and `chunked_req is None` and `len(waiting_queue) <= 1`):
      returns `None` so solo long prompts run unchunked in 1 pass (0% chunking tax).
    - Under contention (active SID decode OR queue depth >= 2 OR continuing chunk):
      bounds the prefill step to `contention_chunk_tokens` (e.g. 1,024 tokens, ~5 ms)
      so neither D3 decode cohorts nor newly arriving short prompts are blocked by
      multi-request 4,096..8,192-token prefill boulders.
    - Furthermore, if `chunked_req` is mid-flight while active rows are ALREADY at
      `max_graph_rows`, caps `chunk_size` below `rem_chunked_tokens` (down to 1 page)
      if completing `chunked_req` right now would spawn 256 member rows past the
      CUDA graph ceiling!
    """
    if contention_chunk_tokens <= 0 or running_sid.unsupported_mixed:
        return None

    has_contention = (
        running_sid.has_sid
        or chunked_req is not None
        or len(waiting_queue) >= 2
    )
    if not has_contention:
        return None

    limit = max(page_size, (contention_chunk_tokens // page_size) * page_size)

    # Graph-ceiling guard on final chunk completion: if `chunked_req` is a beam
    # request whose final chunk would spawn `beam_width` rows past `max_graph_rows`,
    # hold back its final page until 1 decode step frees room, unless it only has
    # <= page_size tokens left (in which case `_should_defer_prefill` already deferred).
    if (
        chunked_req is not None
        and chunked_req.beam_group is not None
        and max_graph_rows > 0
        and (running_sid.active_rows + int(chunked_req.beam_group.beam_width))
        > max_graph_rows
    ):
        rem = len(chunked_req.origin_input_ids) - int(chunked_req.prefix_len)
        if rem > page_size:
            holdback = ((rem - page_size) // page_size) * page_size
            if holdback >= page_size:
                limit = min(limit, holdback)

    # If only short prompts are waiting (no long prompt at head and no chunked_req),
    # allow coalescing multiple short prompts up to `contention_chunk_tokens`!
    _ = short_prompt_max_tokens
    return limit


def compute_wave_prefill_token_cap(
    *,
    running_sid: RunningSidSnapshot,
    waiting_queue,
    batch_token_cap: int,
    short_prompt_max_tokens: int,
    enable_short_wave_isolation: bool,
    now: float,
    aging_tokens_per_ms: float,
) -> int | None:
    """Zero-split whole-request Batch Token Cap + Short-Wave Isolation (`wave_guard`).

    Unlike sub-request chunked prefill (`chunk=512/1024`), which splits a single
    `2,048`-token request across 2..4 forward passes (paying `2..4x` model weight
    reads and extra forward launches), `compute_wave_prefill_token_cap` sets
    `max_prefill_tokens` WITHOUT enabling sub-request chunking (`chunked_prefill_size`
    stays `None`, where SGLang's `PrefillAdder` always admits the head request whole
    and stops before a 2nd request exceeds `rem_input_tokens`!):
    1. When `running_sid.has_sid` is True (active beams waiting in `D2`/`D3`), caps
       `max_prefill_tokens` at `batch_token_cap` (`2,048`), so at most ONE `2,048`-tok
       request (or up to 8 `256`-tok requests) runs per prefill pass—eliminating
       `4,096..8,192`-tok multi-boulder stalls (`20..35 ms`) with **0 extra forward passes**!
    2. When `enable_short_wave_isolation` is True and the highest-priority waiting
       request (after aging-SJF) is a short prompt (`<= short_prompt_max_tokens`),
       caps `max_prefill_tokens` to the sum of consecutive short prompts in queue
       (capped at `batch_token_cap`), preventing an unaged `2,048`-tok boulder from
       piggybacking onto a fast `256`-tok short wave!
    """
    if batch_token_cap <= 0 or running_sid.unsupported_mixed or not waiting_queue:
        return None

    ordered = reorder_waiting_aging_sjf(
        ordered=list(waiting_queue),
        now=now,
        aging_tokens_per_ms=aging_tokens_per_ms,
    )
    head_work = max(1, len(ordered[0].origin_input_ids) - int(ordered[0].prefix_len))

    if enable_short_wave_isolation and head_work <= short_prompt_max_tokens:
        short_sum = 0
        has_long_behind = False
        for r in ordered:
            w = max(1, len(r.origin_input_ids) - int(r.prefix_len))
            if w <= short_prompt_max_tokens:
                if short_sum + w <= batch_token_cap:
                    short_sum += w
            else:
                has_long_behind = True
                break
        if has_long_behind and short_sum > 0:
            return short_sum

    if running_sid.has_sid:
        return max(head_work, batch_token_cap)
    return None


def compute_mid_chunk_short_reservation(
    *,
    chunked_req,
    waiting_queue,
    budget: int,
    page_size: int,
    now: float,
    aging_tokens_per_ms: float,
    short_prompt_max_tokens: int,
) -> int | None:
    """Reserve token budget inside an active `chunked_req` pass for higher-priority
    short SID requests waiting in `waiting_queue`, so short requests co-run and finish
    their entire prefill immediately alongside a smaller slice of `chunked_req`!"""
    if (
        chunked_req is None
        or chunked_req.beam_group is None
        or budget < 2 * page_size
        or not waiting_queue
    ):
        return None
    if not all(r.beam_group is not None for r in waiting_queue):
        return None

    chunked_score = aging_sjf_score(
        req=chunked_req, now=now, aging_tokens_per_ms=aging_tokens_per_ms
    )
    reserved = 0
    for req in waiting_queue:
        work = max(1, len(req.origin_input_ids) - int(req.prefix_len))
        if work > short_prompt_max_tokens:
            continue
        req_score = aging_sjf_score(
            req=req, now=now, aging_tokens_per_ms=aging_tokens_per_ms
        )
        if req_score >= chunked_score:
            continue
        charge = ((work + page_size - 1) // page_size) * page_size
        # Leave at least `min_chunk_progress` (256 tokens or 1 page) for `chunked_req`
        min_keep = min(256, page_size) if budget < 512 else 256
        if reserved + charge > budget - min_keep:
            break
        reserved += charge

    if reserved <= 0:
        return None
    capped = ((budget - reserved) // page_size) * page_size
    return capped if capped >= page_size else None
