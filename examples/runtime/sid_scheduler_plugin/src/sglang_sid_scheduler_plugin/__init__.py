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
"""Out-of-tree SGLang scheduler plugin (`sglang.srt.plugins`) for GR/SID beam search.

Modes (`SID_SCHED_MODE`):
- `observe`: Passive telemetry without altering scheduling decisions.
- `policy`: Defers prefill when >= `SID_SCHED_FINISH_RATIO` of active beam rows
  finish on the upcoming decode step unless `head_wait_ms + est_next_ms >= W`.
- `graph_guard`: Enforces the live `BeamDecodeCudaGraphRunner` row ceiling so
  decode batches never spill into eager Python execution, protects finishing or
  saturated decode cohorts (`finish_ratio >= 0.5` or `active_rows >= soft_cap`)
  within the wait budget `W`, and orders waiting SID requests by starvation-safe
  aging shortest-prefill-first (`rem_prefill_tokens - aging_tok_per_ms * wait_ms`).
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import msgspec

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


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


class SidSchedulerState:
    def __init__(self) -> None:
        self.mode: str = os.environ.get("SID_SCHED_MODE", "off").strip().lower()
        self.wait_budget_ms: float = _env_float("SID_SCHED_WAIT_BUDGET_MS", 18.43)
        self.finish_row_ratio_threshold: float = _env_float(
            "SID_SCHED_FINISH_RATIO", 0.5
        )
        # Measured on Qwen3-0.6B SM120: 3 x 256 = 768 rows saturates decode Tensor/DRAM;
        # growing past it stalls active cohorts unless waiting work approaches W.
        self.soft_batch_cap_rows: int = _env_int("SID_SCHED_SOFT_CAP_ROWS", 768)
        self.configured_max_graph_rows: int = _env_int("SID_SCHED_MAX_GRAPH_ROWS", 0)
        # Disable wait-budget override under sustained offline batching (`0` = pure drain
        # once `finish_ratio >= threshold` or `active_rows >= soft_cap`, maximizing batch
        # throughput when beam_width >= 1,800 saturates Tensor Cores in a single group).
        self.enable_wait_budget: bool = _env_bool("SID_SCHED_ENABLE_WAIT_BUDGET", True)
        # 96 tok/ms lets a 2,048-token prompt overtake a 256-token prompt after ~18.7 ms (~W).
        self.aging_tokens_per_ms: float = _env_float("SID_SCHED_AGING_TOK_PER_MS", 96.0)
        self.enable_aging_sjf: bool = _env_bool("SID_SCHED_ENABLE_AGING_SJF", True)
        self.max_decision_samples: int = _env_int("SID_SCHED_MAX_SAMPLES", 256)
        self.trace_path: str = os.environ.get("SID_SCHED_TRACE_PATH", "").strip()
        self.reset_on_read: bool = _env_bool("SID_SCHED_RESET_ON_READ", False)

        # Calibrated P95 decode step costs in ms on RTX PRO 6000 (Qwen3-0.6B, W=256).
        self.cost_table_ms: dict[str, float] = {
            "256:short": 3.363,
            "256:long": 3.794,
            "512:short": 5.381,
            "512:long": 5.936,
            "768:short": 7.451,
            "768:long": 8.162,
            "1024:short": 8.687,
            "1024:long": 9.646,
            "default_per_256_rows": 3.794,
        }
        cost_json = os.environ.get("SID_SCHED_COST_TABLE_JSON", "").strip()
        if cost_json:
            path = Path(cost_json)
            loaded = json.loads(path.read_text() if path.is_file() else cost_json)
            for k, v in loaded.items():
                self.cost_table_ms[str(k)] = float(v)

        self._trace_fp = None
        if self.trace_path:
            tp = Path(self.trace_path)
            tp.parent.mkdir(parents=True, exist_ok=True)
            self._trace_fp = tp.open("a", encoding="utf-8", buffering=1)

        self._cached_max_beam_graph_rows: int | None = None
        self.reset()

    def reset(self) -> None:
        self.counts: Counter[str] = Counter()
        self.kv_high_water_used_tokens: int = 0
        self.kv_total_capacity_tokens: int = 0
        self.row_high_water_used: int = 0
        self.row_total_capacity: int = 0
        self.max_decode_physical_rows: int = 0
        self.max_decode_logical_reqs: int = 0
        self.decode_row_hist: Counter[str] = Counter()
        self.prefill_wait_ms_samples: list[float] = []
        self.budget_overrun_ms_samples: list[float] = []
        self.decision_samples: list[dict[str, Any]] = []
        self.decode_step_ms_by_bucket: dict[str, list[float]] = {}
        self._open_batch_info: dict[int, tuple[str, int, str, float]] = {}
        self._last_decode_result_ts: float = 0.0
        self._pending_prefill_check: dict[str, Any] | None = None

    def resolve_max_beam_graph_rows(self, scheduler) -> int:
        if self.configured_max_graph_rows > 0:
            return self.configured_max_graph_rows
        if self._cached_max_beam_graph_rows is not None:
            return self._cached_max_beam_graph_rows
        detected = 0
        if scheduler.tp_worker is not None:
            from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
                BeamDecodeCudaGraphRunner,
            )

            graph_runner = scheduler.tp_worker.model_runner.decode_cuda_graph_runner
            if isinstance(graph_runner, BeamDecodeCudaGraphRunner):
                beam_inputs = graph_runner._beam_graph_inputs
                capture_bs = graph_runner.capture_bs
                if beam_inputs is not None and capture_bs:
                    valid = [
                        int(sz) for sz in capture_bs if beam_inputs.can_capture(int(sz))
                    ]
                    if valid:
                        detected = max(valid)
        self._cached_max_beam_graph_rows = detected
        return detected

    def write_trace(self, record: dict[str, Any]) -> None:
        if self._trace_fp is not None:
            self._trace_fp.write(json.dumps(record, separators=(",", ":")) + "\n")

    def estimate_next_decode_ms(
        self, *, active_beam_rows: int, max_prompt_len: int
    ) -> float:
        ctx_bucket = "long" if max_prompt_len > 512 else "short"
        exact_key = f"{active_beam_rows}:{ctx_bucket}"
        if exact_key in self.cost_table_ms:
            return self.cost_table_ms[exact_key]
        row_key = str(active_beam_rows)
        if row_key in self.cost_table_ms:
            return self.cost_table_ms[row_key]
        candidates: list[tuple[int, float]] = []
        for k, v in self.cost_table_ms.items():
            if k.endswith(f":{ctx_bucket}"):
                prefix = k.split(":", 1)[0]
                if prefix.isdigit() and int(prefix) >= active_beam_rows:
                    candidates.append((int(prefix), v))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]
        base = self.cost_table_ms.get("default_per_256_rows", 3.794)
        return base * max(1.0, active_beam_rows / 256.0)


STATE = SidSchedulerState()


def _inspect_running_sid(running_batch) -> RunningSidSnapshot:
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


def _inspect_waiting_head(*, chunked_req, waiting_queue, now: float) -> WaitingHeadSnapshot:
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


def around_get_num_allocatable_reqs(
    original_fn,
    self,
    running_bs: int,
    beam_width: int | None = None,
    running_batch=None,
    num_held_rows: int = 0,
    admitted_reqs=(),
    *args,
    **kwargs,
):
    res = original_fn(
        self,
        running_bs,
        beam_width,
        running_batch=running_batch,
        num_held_rows=num_held_rows,
        admitted_reqs=admitted_reqs,
        *args,
        **kwargs,
    )
    if STATE.mode != "graph_guard" or beam_width is None or beam_width <= 1 or res <= 0:
        return res

    max_graph_rows = STATE.resolve_max_beam_graph_rows(self)
    if max_graph_rows <= 0:
        return res

    active_batch = running_batch if running_batch is not None else self.running_batch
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
    capped = len(admitted_reqs) + remaining_new_groups
    if capped < res:
        STATE.counts["graph_guard.capped_admission_slots"] += 1
        return capped
    return res


def around_calc_priority(
    original_fn,
    self,
    waiting,
    running_batch=None,
    processed_tokens: int = 0,
    bootstrap_queue=(),
    chunked_req=None,
    *args,
    **kwargs,
):
    ordered = original_fn(
        self,
        waiting,
        running_batch=running_batch,
        processed_tokens=processed_tokens,
        bootstrap_queue=bootstrap_queue,
        chunked_req=chunked_req,
        *args,
        **kwargs,
    )
    if (
        STATE.mode != "graph_guard"
        or not STATE.enable_aging_sjf
        or len(ordered) <= 1
        or self.enable_priority_scheduling
    ):
        return ordered

    if not all(r.beam_group is not None for r in ordered):
        return ordered

    now = time.perf_counter()
    aging = STATE.aging_tokens_per_ms

    def _score(req) -> float:
        rem_prefill = len(req.origin_input_ids) - int(req.prefix_len)
        entry = req.time_stats.wait_queue_entry_time
        waited_ms = max(0.0, (now - entry) * 1000.0) if entry > 0 else 0.0
        return float(rem_prefill) - aging * waited_ms

    reordered = sorted(ordered, key=_score)
    if reordered != ordered:
        STATE.counts["graph_guard.sjf_reordered"] += 1
    return reordered


def around_should_defer_prefill(original_fn, self, running_batch, *args, **kwargs):
    if STATE.mode == "off":
        return original_fn(self, running_batch, *args, **kwargs)

    STATE.counts["sched.calls"] += 1
    now = time.perf_counter()

    kv_avail = int(self.token_to_kv_pool_allocator.available_size())
    kv_cap = int(self.max_total_num_tokens)
    kv_used = max(0, kv_cap - kv_avail)
    if kv_used > STATE.kv_high_water_used_tokens:
        STATE.kv_high_water_used_tokens = kv_used
    STATE.kv_total_capacity_tokens = kv_cap

    row_avail = int(self.req_to_token_pool.available_size())
    row_cap = int(self.req_to_token_pool.size)
    row_used = max(0, row_cap - row_avail)
    if row_used > STATE.row_high_water_used:
        STATE.row_high_water_used = row_used
    STATE.row_total_capacity = row_cap

    sid = _inspect_running_sid(running_batch)
    wait = _inspect_waiting_head(
        chunked_req=self.chunked_req, waiting_queue=self.waiting_queue, now=now
    )
    STATE._pending_prefill_check = None

    if STATE.mode == "observe":
        defer = bool(original_fn(self, running_batch, *args, **kwargs))
        if not sid.has_sid:
            reason = "unsupported_batch" if sid.unsupported_mixed else "no_running_sid"
        elif not wait.has_waiting:
            reason = "no_waiting_prefill"
        else:
            STATE.counts["contention.total"] += 1
            reason = "native_defer_interval" if defer else "native_allow_prefill"
            if defer:
                STATE.counts["contention.deferred"] += 1
            else:
                STATE.counts["contention.allow_prefill"] += 1
                STATE._pending_prefill_check = {
                    "ts": now,
                    "head_rid": wait.head_rid,
                    "head_wait_ms": round(wait.head_wait_ms, 3),
                    "running_reqs": sid.num_sid_reqs,
                    "active_rows": sid.active_rows,
                    "kv_avail": kv_avail,
                    "row_avail": row_avail,
                }
        STATE.counts[f"reason.{reason}"] += 1
        if sid.has_sid and wait.has_waiting:
            rec = {
                "event": "decision",
                "mode": "observe",
                "ts": now,
                "defer": defer,
                "reason": reason,
                "running_reqs": sid.num_sid_reqs,
                "active_rows": sid.active_rows,
                "finishing_rows": sid.finishing_rows,
                "depth_hist": sid.depth_hist,
                "waiting_len": wait.waiting_len,
                "has_chunked": wait.has_chunked,
                "head_rid": wait.head_rid,
                "head_wait_ms": round(wait.head_wait_ms, 3),
                "kv_avail": kv_avail,
                "row_avail": row_avail,
            }
            if len(STATE.decision_samples) < STATE.max_decision_samples:
                STATE.decision_samples.append(rec)
            STATE.write_trace(rec)
        return defer

    if sid.unsupported_mixed or self.require_mlp_sync:
        STATE.counts["reason.unsupported_delegate"] += 1
        return original_fn(self, running_batch, *args, **kwargs)

    if not sid.has_sid:
        STATE.counts["reason.no_running_sid"] += 1
        if wait.has_waiting:
            STATE._pending_prefill_check = {
                "ts": now,
                "head_rid": wait.head_rid,
                "head_wait_ms": round(wait.head_wait_ms, 3),
                "running_reqs": 0,
                "active_rows": 0,
                "kv_avail": kv_avail,
                "row_avail": row_avail,
            }
        return original_fn(self, running_batch, *args, **kwargs)

    if not wait.has_waiting:
        STATE.counts["reason.no_waiting_prefill"] += 1
        return original_fn(self, running_batch, *args, **kwargs)

    STATE.counts["contention.total"] += 1
    est_next_ms = STATE.estimate_next_decode_ms(
        active_beam_rows=sid.active_rows, max_prompt_len=sid.max_prompt_len
    )
    projected_wait_ms = wait.head_wait_ms + est_next_ms
    finish_ratio = (
        (sid.finishing_rows / sid.active_rows) if sid.active_rows > 0 else 0.0
    )

    if STATE.mode == "graph_guard":
        max_graph_rows = STATE.resolve_max_beam_graph_rows(self)
        would_exceed_graph = (
            max_graph_rows > 0
            and (sid.active_rows + max(wait.head_beam_width, 1)) > max_graph_rows
        )
        if would_exceed_graph:
            defer = True
            reason = "graph_cap_defer_prefill"
            STATE.counts["contention.deferred"] += 1
            STATE.counts["graph_guard.defer_at_cap"] += 1
        elif finish_ratio >= STATE.finish_row_ratio_threshold:
            if STATE.enable_wait_budget and projected_wait_ms >= STATE.wait_budget_ms:
                defer = False
                reason = "budget_reached_allow_prefill"
                STATE.counts["contention.allow_prefill"] += 1
                STATE.counts["contention.allow_budget"] += 1
            else:
                defer = True
                reason = "high_finish_ratio_defer_prefill"
                STATE.counts["contention.deferred"] += 1
        elif sid.active_rows >= STATE.soft_batch_cap_rows:
            if STATE.enable_wait_budget and projected_wait_ms >= STATE.wait_budget_ms:
                defer = False
                reason = "soft_cap_budget_allow_prefill"
                STATE.counts["contention.allow_prefill"] += 1
                STATE.counts["contention.allow_budget"] += 1
            else:
                defer = True
                reason = "soft_cap_defer_prefill"
                STATE.counts["contention.deferred"] += 1
        else:
            defer = bool(original_fn(self, running_batch, *args, **kwargs))
            reason = (
                "low_rows_co_batch_allow" if not defer else "low_rows_delegate_defer"
            )
            if defer:
                STATE.counts["contention.deferred"] += 1
            else:
                STATE.counts["contention.allow_prefill"] += 1
                STATE.counts["contention.allow_fill_batch"] += 1
    else:
        if projected_wait_ms >= STATE.wait_budget_ms:
            defer = False
            reason = "budget_reached_allow_prefill"
            STATE.counts["contention.allow_prefill"] += 1
            STATE.counts["contention.allow_budget"] += 1
        elif finish_ratio >= STATE.finish_row_ratio_threshold:
            defer = True
            reason = "high_finish_ratio_defer_prefill"
            STATE.counts["contention.deferred"] += 1
        else:
            defer = bool(original_fn(self, running_batch, *args, **kwargs))
            reason = (
                "low_finish_ratio_delegate_allow"
                if not defer
                else "low_finish_ratio_delegate_defer"
            )
            if defer:
                STATE.counts["contention.deferred"] += 1
            else:
                STATE.counts["contention.allow_prefill"] += 1
                STATE.counts["contention.allow_fill_batch"] += 1

    STATE.counts[f"reason.{reason}"] += 1
    if not defer:
        STATE._pending_prefill_check = {
            "ts": now,
            "head_rid": wait.head_rid,
            "head_wait_ms": round(wait.head_wait_ms, 3),
            "running_reqs": sid.num_sid_reqs,
            "active_rows": sid.active_rows,
            "kv_avail": kv_avail,
            "row_avail": row_avail,
        }

    rec = {
        "event": "decision",
        "mode": STATE.mode,
        "ts": now,
        "defer": defer,
        "reason": reason,
        "running_reqs": sid.num_sid_reqs,
        "active_rows": sid.active_rows,
        "finishing_rows": sid.finishing_rows,
        "finish_ratio": round(finish_ratio, 3),
        "depth_hist": sid.depth_hist,
        "waiting_len": wait.waiting_len,
        "has_chunked": wait.has_chunked,
        "head_rid": wait.head_rid,
        "head_wait_ms": round(wait.head_wait_ms, 3),
        "est_next_ms": round(est_next_ms, 3),
        "projected_wait_ms": round(projected_wait_ms, 3),
        "wait_budget_ms": STATE.wait_budget_ms,
        "kv_avail": kv_avail,
        "row_avail": row_avail,
    }
    if len(STATE.decision_samples) < STATE.max_decision_samples:
        STATE.decision_samples.append(rec)
    STATE.write_trace(rec)
    return defer


def around_get_new_batch_prefill(original_fn, self, running_batch, *args, **kwargs):
    plan = original_fn(self, running_batch, *args, **kwargs)
    if STATE.mode == "off":
        return plan

    pending = STATE._pending_prefill_check
    STATE._pending_prefill_check = None
    new_batch = plan.batch_to_run

    if new_batch is not None and not new_batch.is_empty():
        now = time.perf_counter()
        STATE.counts["prefill.admitted_batches"] += 1
        STATE.counts["prefill.admitted_reqs"] += len(new_batch.reqs)
        if pending is not None and pending["running_reqs"] > 0:
            STATE.counts["contention.admitted"] += 1
        for req in new_batch.reqs:
            entry = req.time_stats.wait_queue_entry_time
            if entry > 0:
                w_ms = max(0.0, (now - entry) * 1000.0)
                if len(STATE.prefill_wait_ms_samples) < 20000:
                    STATE.prefill_wait_ms_samples.append(w_ms)
                if w_ms > STATE.wait_budget_ms:
                    STATE.counts["prefill.wait_over_budget_reqs"] += 1
                    if len(STATE.budget_overrun_ms_samples) < 20000:
                        STATE.budget_overrun_ms_samples.append(
                            w_ms - STATE.wait_budget_ms
                        )
    elif pending is not None:
        STATE.counts["prefill.blocked_by_resources"] += 1
        if pending["running_reqs"] > 0:
            STATE.counts["contention.blocked_by_resources"] += 1
        if self.prefill_admission_no_token:
            STATE.counts["prefill.blocked_no_kv_token"] += 1
        elif running_batch.batch_is_full:
            STATE.counts["prefill.blocked_batch_or_rows_full"] += 1
        else:
            STATE.counts["prefill.blocked_other"] += 1
        if STATE._trace_fp is not None:
            STATE.write_trace(
                {
                    "event": "prefill_blocked",
                    "ts": time.perf_counter(),
                    **pending,
                    "no_token": bool(self.prefill_admission_no_token),
                    "batch_is_full": bool(running_batch.batch_is_full),
                }
            )
    return plan


def around_run_batch(original_fn, self, batch, *args, **kwargs):
    if STATE.mode == "off" or batch is None:
        return original_fn(self, batch, *args, **kwargs)

    is_decode = batch.forward_mode.is_decode()
    t_launch = time.perf_counter()
    res = original_fn(self, batch, *args, **kwargs)

    kv_avail = int(self.token_to_kv_pool_allocator.available_size())
    kv_cap = int(self.max_total_num_tokens)
    kv_used = max(0, kv_cap - kv_avail)
    if kv_used > STATE.kv_high_water_used_tokens:
        STATE.kv_high_water_used_tokens = kv_used
    STATE.kv_total_capacity_tokens = kv_cap

    if is_decode:
        n_reqs = len(batch.reqs)
        phys_rows = (
            int(batch.req_pool_indices.shape[0])
            if batch.req_pool_indices is not None
            else n_reqs
        )
        can_graph = bool(res.can_run_cuda_graph)
        STATE.counts["forward.decode.batches"] += 1
        STATE.counts[
            "forward.decode.graph" if can_graph else "forward.decode.eager"
        ] += 1
        STATE.counts["forward.decode.logical_reqs_sum"] += n_reqs
        STATE.counts["forward.decode.physical_rows_sum"] += phys_rows
        if n_reqs >= 2:
            STATE.counts["forward.decode.multi_req_batches"] += 1
        if phys_rows > STATE.max_decode_physical_rows:
            STATE.max_decode_physical_rows = phys_rows
        if n_reqs > STATE.max_decode_logical_reqs:
            STATE.max_decode_logical_reqs = n_reqs
        STATE.decode_row_hist[str(phys_rows)] += 1
        if STATE._trace_fp is not None:
            STATE.write_trace(
                {
                    "event": "run_decode",
                    "ts": t_launch,
                    "iter": int(batch.forward_iter),
                    "rids": [str(r.rid) for r in batch.reqs],
                    "logical_reqs": n_reqs,
                    "physical_rows": phys_rows,
                    "graph": can_graph,
                    "depths_generated": [
                        int(r.beam_group.num_generated)
                        for r in batch.reqs
                        if r.beam_group is not None
                    ],
                }
            )
        max_plen = max((len(r.origin_input_ids) for r in batch.reqs), default=0)
        ctx_b = "long" if max_plen > 512 else "short"
        STATE._open_batch_info[int(batch.forward_iter)] = (
            "decode",
            phys_rows,
            ctx_b,
            t_launch,
        )
    elif batch.forward_mode.is_extend():
        can_graph = bool(res.can_run_cuda_graph)
        STATE.counts["forward.prefill.batches"] += 1
        STATE.counts[
            "forward.prefill.graph" if can_graph else "forward.prefill.eager"
        ] += 1
        STATE._last_decode_result_ts = 0.0
        if STATE._trace_fp is not None:
            STATE.write_trace(
                {
                    "event": "run_prefill",
                    "ts": t_launch,
                    "iter": int(batch.forward_iter),
                    "rids": [str(r.rid) for r in batch.reqs],
                    "extend_tokens": int(batch.extend_num_tokens or 0),
                    "graph": can_graph,
                }
            )
    return res


def around_process_batch_result(original_fn, self, batch, result, *args, **kwargs):
    out = original_fn(self, batch, result, *args, **kwargs)
    if STATE.mode == "off" or batch is None:
        return out
    now = time.perf_counter()
    f_iter = int(batch.forward_iter)
    info = STATE._open_batch_info.pop(f_iter, None)
    if batch.forward_mode.is_decode():
        if STATE._last_decode_result_ts > 0.0 and info is not None:
            _, phys_rows, ctx_b, _ = info
            dt_ms = (now - STATE._last_decode_result_ts) * 1000.0
            if 0.2 <= dt_ms <= 200.0:
                bkey = f"{phys_rows}:{ctx_b}"
                arr = STATE.decode_step_ms_by_bucket.setdefault(bkey, [])
                if len(arr) < 2000:
                    arr.append(dt_ms)
        STATE._last_decode_result_ts = now
        if STATE._trace_fp is not None:
            STATE.write_trace(
                {
                    "event": "done_decode",
                    "ts": now,
                    "iter": f_iter,
                    "rids": [str(r.rid) for r in batch.reqs],
                }
            )
    else:
        STATE._last_decode_result_ts = 0.0
        if STATE._trace_fp is not None and batch.forward_mode.is_extend():
            STATE.write_trace(
                {
                    "event": "done_prefill",
                    "ts": now,
                    "iter": f_iter,
                    "rids": [str(r.rid) for r in batch.reqs],
                }
            )
    return out


def around_get_internal_state(original_fn, self, recv_req, *args, **kwargs):
    out = original_fn(self, recv_req, *args, **kwargs)
    waits = sorted(STATE.prefill_wait_ms_samples)
    overruns = sorted(STATE.budget_overrun_ms_samples)

    def _pct(arr: list[float], q: float) -> float:
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, max(0, int(round((len(arr) - 1) * q))))
        return round(arr[idx], 3)

    payload = {
        "mode": STATE.mode,
        "wait_budget_ms": STATE.wait_budget_ms,
        "finish_row_ratio_threshold": STATE.finish_row_ratio_threshold,
        "soft_batch_cap_rows": STATE.soft_batch_cap_rows,
        "enable_wait_budget": STATE.enable_wait_budget,
        "max_beam_graph_rows": STATE.resolve_max_beam_graph_rows(self),
        "aging_tokens_per_ms": STATE.aging_tokens_per_ms,
        "enable_aging_sjf": STATE.enable_aging_sjf,
        "cost_table_ms": dict(STATE.cost_table_ms),
        "counts": dict(STATE.counts),
        "decode_row_hist": dict(STATE.decode_row_hist),
        "kv_high_water_used_tokens": STATE.kv_high_water_used_tokens,
        "kv_total_capacity_tokens": STATE.kv_total_capacity_tokens,
        "row_high_water_used": STATE.row_high_water_used,
        "row_total_capacity": STATE.row_total_capacity,
        "max_decode_physical_rows": STATE.max_decode_physical_rows,
        "max_decode_logical_reqs": STATE.max_decode_logical_reqs,
        "prefill_wait_ms": {
            "count": len(waits),
            "p50": _pct(waits, 0.50),
            "p95": _pct(waits, 0.95),
            "p99": _pct(waits, 0.99),
            "max": round(waits[-1], 3) if waits else 0.0,
        },
        "budget_overrun_ms": {
            "count": len(overruns),
            "p50": _pct(overruns, 0.50),
            "p95": _pct(overruns, 0.95),
            "p99": _pct(overruns, 0.99),
            "max": round(overruns[-1], 3) if overruns else 0.0,
        },
        "decode_step_ms_calibrated": {
            k: {
                "count": len(v),
                "p50": _pct(sorted(v), 0.50),
                "p95": _pct(sorted(v), 0.95),
            }
            for k, v in sorted(STATE.decode_step_ms_by_bucket.items())
            if v
        },
        "decision_samples": list(STATE.decision_samples),
    }
    out.internal_state["sid_scheduler_plugin"] = payload
    if _env_bool("SID_SCHED_RESET_ON_INTERNAL_STATE", False) or STATE.reset_on_read:
        STATE.reset()
    return out


def register_plugin() -> None:
    """Entry point invoked by `sglang.srt.plugins.load_plugins()`."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if STATE.mode == "off":
        logger.info("sid_scheduler plugin loaded in OFF mode (no hooks registered).")
        return

    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill",
        around_should_defer_prefill,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill",
        around_get_new_batch_prefill,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.run_batch",
        around_run_batch,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.process_batch_result",
        around_process_batch_result,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.get_internal_state",
        around_get_internal_state,
        HookType.AROUND,
    )
    if STATE.mode == "graph_guard":
        HookRegistry.register(
            "sglang.srt.managers.scheduler.Scheduler.get_num_allocatable_reqs",
            around_get_num_allocatable_reqs,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.managers.schedule_policy.SchedulePolicy.calc_priority",
            around_calc_priority,
            HookType.AROUND,
        )
    logger.info(
        "Registered sid_scheduler plugin hooks (mode=%s, W=%.2f ms, finish_ratio=%.2f, soft_cap=%d)",
        STATE.mode,
        STATE.wait_budget_ms,
        STATE.finish_row_ratio_threshold,
        STATE.soft_batch_cap_rows,
    )
