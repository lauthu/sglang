# Out-of-Tree SID Beam-Search Scheduler Plugin (`sid_scheduler`)

`sglang-sid-scheduler-plugin` is an out-of-tree `sglang.srt.plugins` package tailored for multi-request **Semantic ID (SID) / Generative Recommendation (GR)** beam-search serving (`beam_width=256`, short fixed-depth constrained trie decoding such as `max_new_tokens=3` where prefill selects `SID_1` and two decode steps generate `D2` and `D3`).

It requires **zero patches to SGLang core**: hooks are registered through `HookRegistry` (`HookType.AROUND`) when `SGLANG_PLUGINS=sid_scheduler` is enabled.

---

## Why SID Beam Search Needs Dedicated Contention & Admission Control

Under multi-request arrivals (`256`-token and `2,048`-token user history prompts, `beam_width=256`, `3` SID tokens), SGLang's default `Scheduler` exhibits three structural bottlenecks:

1. **Eager Beam-Decode Cliff Past Captured Graph Rows (`> 2,048` rows):**
   - `BeamDecodeCudaGraphRunner` captures beam decode CUDA graphs up to `--cuda-graph-max-bs` (default `8 * 256 = 2,048` rows on single-GPU serving).
   - Meanwhile `req_to_token_pool` often holds `4,096+` row slots. During arrival bursts, native prefill admission admits a 9th–16th beam group (`2,304–4,096` rows), spilling the entire decode batch out of `BeamDecodeCudaGraphRunner` into eager Python execution (`~50 ms/step` vs `~14 ms` graph — a **`3.5x` step-time cliff**).
2. **Premature Interruption of Finishing (`D3`) & Saturated (`>= 768` rows) Decode Cohorts:**
   - Default SGLang prioritizes prefill on every iteration (`--prefill-decode-interval 1`). When an active cohort has already completed `D2` (`rem_steps == 1`), admitting a `2,048`-token prefill (`~11.5 ms`) stalls `256–1,024` nearly-completed beams that would otherwise finish and release their row/KV slots in `3.4–8.2 ms`.
   - Conversely, static `--prefill-decode-interval 2` delays fresh prefills even when only a single `256`-row group is at `D2` (`rem_steps == 2`), forfeiting sub-linear multi-request decode co-batching (`256 -> 512` rows costs `5.4 ms` instead of `2 * 3.4 = 6.8 ms`) and causing severe `P99` queueing spikes on bursts.
3. **FCFS Head-of-Line (HoL) Blocking Across Heterogeneous Prompt Lengths:**
   - Under FCFS waiting-queue order, `256`-token SID requests (`~1.8 ms` prefill) queue behind `2,048`-token requests (`~11.5 ms` prefill) during bursts.

---

## Scheduling Modes (`SID_SCHED_MODE`)

| Mode | Description |
|------|-------------|
| `off` (default) | No hooks registered; zero runtime overhead. |
| `observe` | Passive telemetry only (`Scheduler` decisions unchanged); records contention counts, physical decode row histograms, CUDA graph hit rates, and KV/row high-water marks. |
| `policy` | Remaining-depth-aware deferral with wait-budget guard (`finish_ratio >= SID_SCHED_FINISH_RATIO` defers prefill unless `head_wait_ms + est_next_decode_ms >= SID_SCHED_WAIT_BUDGET_MS`). |
| `graph_guard` (**Recommended**) | Combines (1) **Hard Beam-Graph Ceiling** (`get_num_allocatable_reqs` + `_should_defer_prefill` auto-discover `BeamDecodeCudaGraphRunner` max captured beam rows so `forward.decode.eager == 0`), (2) **Finishing (`D3`) & Soft-Saturation (`>= 768` rows) Deferral** with wait-budget guard `W` while allowing immediate `D2` co-batching below saturation, and (3) **Starvation-Safe Aging Shortest-Prefill-First** (`rem_prefill_tokens - aging_tok_per_ms * waited_ms`) on pure-SID waiting queues. |

Mixed or non-SID batches (any request without `beam_group`, with `stop_token_ids`, or when `require_mlp_sync` / `enable_priority_scheduling` is active) automatically delegate unchanged to SGLang's native scheduler.

---

## Installation & Usage

```bash
pip install --no-deps --no-build-isolation -e examples/runtime/sid_scheduler_plugin

SGLANG_PLUGINS=sid_scheduler \
SID_SCHED_MODE=graph_guard \
SID_SCHED_WAIT_BUDGET_MS=18.43 \
SID_SCHED_SOFT_CAP_ROWS=768 \
SID_SCHED_AGING_TOK_PER_MS=96.0 \
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  ...
```

Live counters, physical decode row histograms, wait-budget distributions, and decision samples are exposed via `GET /server_info` under `internal_states[0]["sid_scheduler_plugin"]`.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SID_SCHED_MODE` | `off` | `off`, `observe`, `policy`, or `graph_guard`. |
| `SID_SCHED_WAIT_BUDGET_MS` | `18.43` | Wait-budget guard `W` (`ms`, typically `L / 4` of E2E P99 SLO `L`). |
| `SID_SCHED_FINISH_RATIO` | `0.5` | Fraction of active beam rows with `rem_steps == 1` (`D3`) that triggers 1-step drain deferral. |
| `SID_SCHED_SOFT_CAP_ROWS` | `768` | Active beam row threshold at or above which decode is treated as saturated (`D2` cohorts drain before admitting fresh prefills, within budget `W`). For ultra-wide beams (`beam_width >= 1,800`, e.g. LinkedIn QRP/LHA), `soft_cap = 768 <= beam_width` automatically drains saturated `1,800+`-row groups before admitting overlapping prefills. |
| `SID_SCHED_ENABLE_WAIT_BUDGET` | `true` | Enforce wait-budget override `W`. Set to `false` for offline batch-throughput pipelines (e.g. LinkedIn QRP) so full multi-request prefill waves form cleanly behind draining `1,800`-beam decode steps while retaining the `BeamDecodeCudaGraphRunner` ceiling and aging-SJF. |
| `SID_SCHED_MAX_GRAPH_ROWS` | `0` | Explicit max beam-graph row cap (`0` = auto-detect from `BeamDecodeCudaGraphRunner`). |
| `SID_SCHED_ENABLE_AGING_SJF` | `true` | Enable starvation-safe aging shortest-prefill-first ordering on pure-SID waiting queues in `graph_guard` mode. |
| `SID_SCHED_AGING_TOK_PER_MS` | `96.0` | Aging slope (`tokens/ms`) so a `2,048`-token prompt overtakes a fresh `256`-token prompt after `~18.7 ms` (`~ W`). |
| `SID_SCHED_COST_TABLE_JSON` | `""` | Optional JSON string or file path overriding calibrated decode step costs (`ms`). |
| `SID_SCHED_RESET_ON_READ` | `false` | Reset telemetry counters after `GET /server_info` reads internal state. |
