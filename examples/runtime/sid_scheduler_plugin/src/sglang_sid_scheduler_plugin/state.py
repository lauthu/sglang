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
"""Runtime configuration, calibrated decode step cost model, and telemetry state."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


class SidSchedulerState:
    def __init__(self) -> None:
        self.mode: str = os.environ.get("SID_SCHED_MODE", "off").strip().lower()
        self.wait_budget_ms: float = env_float("SID_SCHED_WAIT_BUDGET_MS", 18.43)
        self.finish_row_ratio_threshold: float = env_float(
            "SID_SCHED_FINISH_RATIO", 0.5
        )
        # Measured on Qwen3-0.6B SM120: 3 x 256 = 768 rows saturates decode Tensor/DRAM;
        # growing past it stalls active cohorts unless waiting work approaches W.
        self.soft_batch_cap_rows: int = env_int("SID_SCHED_SOFT_CAP_ROWS", 768)
        self.configured_max_graph_rows: int = env_int("SID_SCHED_MAX_GRAPH_ROWS", 0)
        # Disable wait-budget override under sustained offline batching (0 = pure drain
        # once finish_ratio >= threshold or active_rows >= soft_cap, maximizing batch
        # throughput when beam_width >= 1,800 saturates Tensor Cores in a single group).
        self.enable_wait_budget: bool = env_bool("SID_SCHED_ENABLE_WAIT_BUDGET", True)
        # 96 tok/ms lets a 2,048-token prompt overtake a 256-token prompt after ~18.7 ms (~W).
        self.aging_tokens_per_ms: float = env_float("SID_SCHED_AGING_TOK_PER_MS", 96.0)
        self.enable_aging_sjf: bool = env_bool("SID_SCHED_ENABLE_AGING_SJF", True)

        # SID-Aware Adaptive Chunked Prefill (`SID_SCHED_MODE=chunked_guard` or
        # `SID_SCHED_CONTENTION_CHUNK_TOKENS > 0`):
        # Sub-request chunking (`1024`) splits a single 2,048-tok request into 2 forward
        # passes (`~2.4 ms` extra weight-read tax per split), whereas Batch-Level Token
        # Capping (`SID_SCHED_BATCH_TOKEN_CAP = 2048` in `wave_guard` mode) runs any
        # single <=2,048-tok request whole in 1 pass while preventing multi-request
        # 4,096..8,192-tok prefill boulders (`~20..35 ms`) from stalling active D2/D3
        # decode cohorts or coalescing fresh long boulders into short-prompt waves!
        self.contention_chunk_tokens: int = env_int(
            "SID_SCHED_CONTENTION_CHUNK_TOKENS",
            1024 if self.mode == "chunked_guard" else 0,
        )
        self.batch_token_cap: int = env_int(
            "SID_SCHED_BATCH_TOKEN_CAP",
            2048 if self.mode == "wave_guard" else 0,
        )
        self.short_prompt_max_tokens: int = env_int(
            "SID_SCHED_SHORT_MAX_TOKENS", 512
        )
        self.enable_short_wave_isolation: bool = env_bool(
            "SID_SCHED_SHORT_WAVE_ISOLATION", self.mode == "wave_guard"
        )
        self.enable_chunk_short_preempt: bool = env_bool(
            "SID_SCHED_CHUNK_SHORT_PREEMPT", True
        )

        self.max_decision_samples: int = env_int("SID_SCHED_MAX_SAMPLES", 256)
        self.trace_path: str = os.environ.get("SID_SCHED_TRACE_PATH", "").strip()
        self.reset_on_read: bool = env_bool("SID_SCHED_RESET_ON_READ", False)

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

    @property
    def is_graph_guard_family(self) -> bool:
        return self.mode in ("graph_guard", "chunked_guard", "wave_guard")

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
