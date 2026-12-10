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
"""`HookRegistry` (`HookType.AROUND`) entrypoints for `sglang_sid_scheduler_plugin`."""

from __future__ import annotations

import logging
import time

from sglang_sid_scheduler_plugin.policy import (
    compute_capped_allocatable_reqs,
    compute_mid_chunk_short_reservation,
    compute_sid_adaptive_chunk_size,
    compute_wave_prefill_token_cap,
    inspect_running_sid,
    inspect_waiting_head,
    reorder_waiting_aging_sjf,
)
from sglang_sid_scheduler_plugin.state import STATE, env_bool

logger = logging.getLogger(__name__)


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
    if (
        not STATE.is_graph_guard_family
        or beam_width is None
        or beam_width <= 1
        or res <= 0
    ):
        return res

    max_graph_rows = STATE.resolve_max_beam_graph_rows(self)
    if max_graph_rows <= 0:
        return res

    active_batch = running_batch if running_batch is not None else self.running_batch
    capped = compute_capped_allocatable_reqs(
        native_res=res,
        beam_width=int(beam_width),
        max_graph_rows=max_graph_rows,
        active_batch=active_batch,
        admitted_reqs=admitted_reqs,
    )
    if capped < res:
        STATE.counts["graph_guard.capped_admission_slots"] += 1
    return capped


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
        not STATE.is_graph_guard_family
        or not STATE.enable_aging_sjf
        or len(ordered) <= 1
        or self.enable_priority_scheduling
    ):
        return ordered

    if not all(r.beam_group is not None for r in ordered):
        return ordered

    reordered = reorder_waiting_aging_sjf(
        ordered=ordered,
        now=time.perf_counter(),
        aging_tokens_per_ms=STATE.aging_tokens_per_ms,
    )
    if reordered != ordered:
        STATE.counts["graph_guard.sjf_reordered"] += 1
    return reordered


def around_shortest_prefill_chunk_limit(
    original_fn,
    self,
    chunked_req,
    waiting_queue,
    budget: int,
    page_size: int,
    *args,
    **kwargs,
):
    native_limit = original_fn(
        self, chunked_req, waiting_queue, budget, page_size, *args, **kwargs
    )
    if (
        not STATE.is_graph_guard_family
        or STATE.contention_chunk_tokens <= 0
        or not STATE.enable_chunk_short_preempt
        or native_limit is not None
    ):
        return native_limit

    limit = compute_mid_chunk_short_reservation(
        chunked_req=chunked_req,
        waiting_queue=waiting_queue,
        budget=budget,
        page_size=page_size,
        now=time.perf_counter(),
        aging_tokens_per_ms=STATE.aging_tokens_per_ms,
        short_prompt_max_tokens=STATE.short_prompt_max_tokens,
    )
    if limit is not None:
        STATE.counts["chunked_guard.short_preempt_reserved"] += 1
    return limit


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

    sid = inspect_running_sid(running_batch)
    wait = inspect_waiting_head(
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

    if STATE.is_graph_guard_family:
        max_graph_rows = STATE.resolve_max_beam_graph_rows(self)
        # Note: if `chunked_req` still has > chunk_tokens left, an intermediate chunk
        # spawns 0 beam rows (`req is chunked_req` skips `select_leader_prefill`!),
        # so only block at `max_graph_rows` when the upcoming pass would finish prefill!
        chunk_spawns_now = True
        if (
            self.chunked_req is not None
            and STATE.contention_chunk_tokens > 0
            and (len(self.chunked_req.origin_input_ids) - int(self.chunked_req.prefix_len))
            > STATE.contention_chunk_tokens
        ):
            chunk_spawns_now = False

        would_exceed_graph = (
            max_graph_rows > 0
            and chunk_spawns_now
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
    # SID-Aware Adaptive Chunked Prefill (`chunked_guard`) or Zero-Split Wave Token
    # Cap + Short-Wave Isolation (`wave_guard`): dynamically adjust scheduler token
    # limits for this pass and restore exact original attributes in `finally`.
    saved_chunk = self.chunked_prefill_size
    saved_max_pref = self.max_prefill_tokens
    applied_override = False
    if STATE.is_graph_guard_family:
        sid = inspect_running_sid(running_batch)
        if STATE.contention_chunk_tokens > 0:
            dyn_chunk = compute_sid_adaptive_chunk_size(
                running_sid=sid,
                chunked_req=self.chunked_req,
                waiting_queue=self.waiting_queue,
                contention_chunk_tokens=STATE.contention_chunk_tokens,
                short_prompt_max_tokens=STATE.short_prompt_max_tokens,
                max_graph_rows=STATE.resolve_max_beam_graph_rows(self),
                page_size=int(self.page_size),
            )
            if dyn_chunk is not None:
                self.chunked_prefill_size = (
                    min(saved_chunk, dyn_chunk) if saved_chunk is not None else dyn_chunk
                )
                self.max_prefill_tokens = min(saved_max_pref, self.chunked_prefill_size)
                applied_override = True
                STATE.counts["chunked_guard.adaptive_chunk_passes"] += 1
            else:
                STATE.counts["chunked_guard.idle_unchunked_passes"] += 1
        elif STATE.batch_token_cap > 0 and self.chunked_req is None:
            wave_cap = compute_wave_prefill_token_cap(
                running_sid=sid,
                waiting_queue=self.waiting_queue,
                batch_token_cap=STATE.batch_token_cap,
                short_prompt_max_tokens=STATE.short_prompt_max_tokens,
                enable_short_wave_isolation=STATE.enable_short_wave_isolation,
                now=time.perf_counter(),
                aging_tokens_per_ms=STATE.aging_tokens_per_ms,
            )
            if wave_cap is not None and wave_cap < saved_max_pref:
                self.max_prefill_tokens = wave_cap
                applied_override = True
                STATE.counts["wave_guard.capped_prefill_passes"] += 1

    try:
        plan = original_fn(self, running_batch, *args, **kwargs)
    finally:
        if applied_override:
            self.chunked_prefill_size = saved_chunk
            self.max_prefill_tokens = saved_max_pref

    if STATE.mode == "off":
        return plan

    pending = STATE._pending_prefill_check
    STATE._pending_prefill_check = None
    new_batch = plan.batch_to_run

    if new_batch is not None and not new_batch.is_empty():
        now = time.perf_counter()
        STATE.counts["prefill.admitted_batches"] += 1
        # Only count newly completed prefill admissions (not mid-chunk continuations)
        # toward `prefill.admitted_reqs` and `prefill_wait_ms_samples` so per-request
        # wait percentiles remain 1-to-1 with requests!
        mid_chunk_req = self.chunked_req
        if mid_chunk_req is not None and any(r is mid_chunk_req for r in new_batch.reqs):
            STATE.counts["chunked_guard.mid_chunk_batches"] += 1
        for req in new_batch.reqs:
            if req is mid_chunk_req:
                continue
            STATE.counts["prefill.admitted_reqs"] += 1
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
        if pending is not None and pending["running_reqs"] > 0:
            STATE.counts["contention.admitted"] += 1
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
        "contention_chunk_tokens": STATE.contention_chunk_tokens,
        "enable_chunk_short_preempt": STATE.enable_chunk_short_preempt,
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
    if env_bool("SID_SCHED_RESET_ON_INTERNAL_STATE", False) or STATE.reset_on_read:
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
    if STATE.is_graph_guard_family:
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
        HookRegistry.register(
            "sglang.srt.managers.schedule_policy.SchedulePolicy.shortest_prefill_chunk_limit",
            around_shortest_prefill_chunk_limit,
            HookType.AROUND,
        )
    logger.info(
        "Registered sid_scheduler plugin hooks (mode=%s, W=%.2f ms, finish_ratio=%.2f, soft_cap=%d, contention_chunk=%d)",
        STATE.mode,
        STATE.wait_budget_ms,
        STATE.finish_row_ratio_threshold,
        STATE.soft_batch_cap_rows,
        STATE.contention_chunk_tokens,
    )
