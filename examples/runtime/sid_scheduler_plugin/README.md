# Out-of-Tree SID Beam-Search Scheduler Plugin (`sid_scheduler`)

`sglang-sid-scheduler-plugin` is an out-of-tree `sglang.srt.plugins` package tailored for multi-request **Semantic ID (SID) / Generative Recommendation (GR)** wide-beam serving (`beam_width = 256..2,000`, short fixed-depth constrained trie decoding such as `max_new_tokens = 3`, where prefill selects `SID_1` and two decode steps generate `D2` and `D3`).

It requires **zero patches to SGLang core**: hooks attach via `HookRegistry.register(..., HookType.AROUND)` when `SGLANG_PLUGINS=sid_scheduler` is set.

---

## Package Layout

SGLang discovers general plugins via `importlib.metadata.entry_points(group="sglang.srt.plugins")`, which accepts any `module.submodule:callable` target (`sid_scheduler = "sglang_sid_scheduler_plugin.hooks:register_plugin"` in `pyproject.toml`):

- `src/sglang_sid_scheduler_plugin/state.py` — Environment configuration, calibrated decode step cost table, live `BeamDecodeCudaGraphRunner` ceiling discovery, and telemetry counters (`SidSchedulerState`).
- `src/sglang_sid_scheduler_plugin/policy.py` — Stateless batch/queue snapshots (`RunningSidSnapshot`, `WaitingHeadSnapshot`), graph-row admission clamping, and prefix-cache-aware aging-SJF scoring.
- `src/sglang_sid_scheduler_plugin/hooks.py` — `HookRegistry` `AROUND` hooks and `register_plugin()`.
- `src/sglang_sid_scheduler_plugin/__init__.py` — Public re-exports.

---

## Why SID Beam Search Needs Dedicated Contention & Admission Control

Under multi-request arrivals (`beam_width = 256..2,000`, `3` SID tokens), SGLang's default `Scheduler` hits three structural bottlenecks:

1. **Eager Beam-Decode Cliff Past Captured Graph Rows (`3.5x` Step Penalty):**
   - `BeamDecodeCudaGraphRunner` captures beam decode CUDA graphs up to `--cuda-graph-max-bs` (`2,048` rows for `W=256`, `6,000` rows for `W=2,000`, `7,200` rows for `W=1,800`), whereas `req_to_token_pool` typically holds `2x` more row slots.
   - Admitting even **1 extra request** past `max_beam_graph_rows` spills the entire decode batch out of `BeamDecodeCudaGraphRunner` into eager Python fallback (`~50 ms/step` vs `~14 ms` graph).
2. **Premature Interruption of Finishing (`D3`) & Saturated Decode Cohorts:**
   - Default SGLang prioritizes prefill on every tick (`--prefill-decode-interval 0`). When an active cohort is at `D3` (`rem_steps == 1`) or already compute-saturated (`>= soft_batch_cap_rows`), admitting a `2,048`-token prefill (`~11.5 ms`) stalls `256..7,200` active beams that would otherwise finish and release row slots in `3.4..14.8 ms`.
   - Conversely, static `--prefill-decode-interval 2` blocks prefill even when a single `256`-row group at `D2` (`rem_steps == 2`) is under-utilizing the GPU (`256 -> 512` rows costs `5.38 ms` instead of `2 * 3.36 = 6.72 ms`, a `+25%` throughput gain) and has no queue wait-budget safety valve.
3. **FCFS Head-of-Line (HoL) Blocking on Heterogeneous Prompts:**
   - Under FCFS waiting-queue order, short `256`-token prompts (`~1.8 ms` prefill) wait behind `2,048`-token prompts (`~11.5 ms` prefill) during bursts.

---

## Scheduling Internals & Hook Execution Flow (`SID_SCHED_MODE=graph_guard`)

On each scheduler tick inside `Scheduler.get_next_batch_to_run`:

```text
1. last_batch merges into running_batch; running_batch.filter_batch() strips
   completed / launch_complete() beam groups.

2. Scheduler._should_defer_prefill(running_batch)  [Hook 1: around_should_defer_prefill]
   - If mixed/ordinary requests or require_mlp_sync: delegate to native SGLang.
   - Else inspect active SID groups (active_rows, finishing_rows where rem_steps == 1)
     and oldest waiting request age (head_wait_ms, projected_wait = head_wait_ms + est_next_ms):
       (a) Hard Graph Cap:
             if active_rows + head_beam_width > max_beam_graph_rows:
                 return True   # NEVER spill decode out of CUDA graphs
       (b) Finishing D3 Cohort (finish_ratio >= SID_SCHED_FINISH_RATIO):
             if SID_SCHED_ENABLE_WAIT_BUDGET and projected_wait >= W:
                 return False  # SLA safety valve: admit waiting prefill
             return True       # Drain D3 in 1 step and free finishing_rows
       (c) Saturated D2 Cohort (active_rows >= SID_SCHED_SOFT_CAP_ROWS):
             if SID_SCHED_ENABLE_WAIT_BUDGET and projected_wait >= W:
                 return False
             return True       # Drain saturated decode batch first
       (d) Under-Saturated D2 Cohort (active_rows < soft_cap and finish_ratio < 0.5):
             return False      # Admit prefill immediately to co-batch into D2/D3!

3. If prefill is NOT deferred -> Scheduler.get_new_batch_prefill(running_batch):
   - SchedulePolicy.calc_priority(waiting_queue)   [Hook 2: around_calc_priority]
       Orders pure-SID waiting requests (when priority scheduling is off) by:
         score(req) = (len(origin_input_ids) - prefix_len) - aging_tok_per_ms * waited_ms
   - Scheduler.get_num_allocatable_reqs(...)       [Hook 3: around_get_num_allocatable_reqs]
       Clamps newly admitted beam groups in `adder.can_run_list` so:
         active_rows + admitted_rows + new_groups * beam_width <= max_beam_graph_rows
```

---

## How to Set the 4 Constraints (`P99 <= L` Online vs. Max-Throughput Offline)

Every request's end-to-end latency is:

```text
E2E_latency = Queue_Wait + Base_Service_Time (Prefill + D2 + D3) + Batch_Stretch
```

1. **Constraint 1 — Hard Graph Ceiling (`SID_SCHED_MAX_GRAPH_ROWS`, default `0` = Auto):**
   - Auto-detected from `BeamDecodeCudaGraphRunner` (`2,048` for `W=256`, `6,000` for `W=2,000`, `7,200` for `W=1,800`). Leave at `0`.
2. **Constraint 2 — Soft Saturation Cap (`SID_SCHED_SOFT_CAP_ROWS`, default `768`):**
   - Run a short probe (`SID_SCHED_MODE=observe`, inspect `GET /server_info` -> `decode_step_ms_calibrated`) at `1, 2, 3, 4` groups and set `soft_cap` where `step_ms / groups` stops shrinking:
     - `W = 256` (`Qwen3-0.6B`): `256` rows = `3.36 ms`, `512` rows = `5.38 ms` (`+25%` throughput), `768` rows = `7.45 ms` (saturated) -> `soft_cap = 768`.
     - `W >= 1,800` (LinkedIn QRP / LHA): `1` group already saturates Tensor Cores (`14.8..28.4 ms/step`, linear `2.0x` scaling at `2` groups) -> any `soft_cap <= beam_width` (including default `768`) drains single ultra-wide groups before admitting overlapping prefills.
3. **Constraint 3 — Queue Wait Budget `W` (`SID_SCHED_WAIT_BUDGET_MS` & `SID_SCHED_ENABLE_WAIT_BUDGET`):**
   - **Online SLA Mode (`P99 <= L`):** Measure unloaded `P99_low` (or take target SLA `L`), set `SID_SCHED_ENABLE_WAIT_BUDGET=1`, and split the slack `(L - P99_low)` evenly between queue wait and batch stretch:
     ```text
     W = (L - P99_low) / 2      (equals L / 4 when L = 2 * P99_low)
     ```
   - **Offline Batch Throughput Mode (no per-request P99 SLA, e.g. LinkedIn QRP):** Set `SID_SCHED_ENABLE_WAIT_BUDGET=0` so full multi-request prefill waves coalesce behind draining decode steps without mid-decode preemption.
4. **Constraint 4 — Aging-SJF Slope (`SID_SCHED_AGING_TOK_PER_MS`, default `96.0`):**
   ```text
   aging_tok_per_ms = (long_prompt_tokens - short_prompt_tokens) / W
   ```
   For `2,048` vs `256` tokens at `W = 18.43 ms`, `(2048 - 256) / 18.43 = 96 tok/ms`, so `256`-token prompts bypass fresh `2,048`-token prompts while any `2,048`-token prompt overtakes a fresh `256`-token prompt after `~18.7 ms` (`~ W`).

---

## Installation & Usage

```bash
pip install --no-deps --no-build-isolation -e examples/runtime/sid_scheduler_plugin

# Online Recall (Latency-Constrained: P99 <= L)
SGLANG_PLUGINS=sid_scheduler \
SID_SCHED_MODE=graph_guard \
SID_SCHED_WAIT_BUDGET_MS=18.43 \
SID_SCHED_SOFT_CAP_ROWS=768 \
SID_SCHED_AGING_TOK_PER_MS=96.0 \
python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B ...

# Offline Batch Tagging (Max Throughput: LinkedIn QRP)
SGLANG_PLUGINS=sid_scheduler \
SID_SCHED_MODE=graph_guard \
SID_SCHED_ENABLE_WAIT_BUDGET=0 \
python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B ...
```

Live counters, physical decode row histograms, wait-budget distributions, and decision samples are exposed via `GET /server_info` under `internal_states[0]["sid_scheduler_plugin"]`.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SID_SCHED_MODE` | `off` | `off`, `observe`, `policy`, `graph_guard`, `wave_guard` (adds whole-request batch token cap + short-wave isolation), or `chunked_guard` (adds contention-gated sub-request chunked prefill + mid-chunk short preemption). |
| `SID_SCHED_BATCH_TOKEN_CAP` | `0` (`2048` in `wave_guard`) | Zero-split whole-request prefill token cap under contention (`chunked_prefill_size` stays `None` so single long requests never split across forward passes, while preventing multi-boulder `8,192+`-tok prefill stalls). |
| `SID_SCHED_SHORT_WAVE_ISOLATION` | `false` (`true` in `wave_guard`) | Isolate waiting short prompts (`<= SID_SCHED_SHORT_MAX_TOKENS`) into fast homogeneous prefill waves ahead of unaged long boulders. |
| `SID_SCHED_CONTENTION_CHUNK_TOKENS` | `0` (`1024` in `chunked_guard`) | Contention-gated sub-request `chunked_prefill_size` (`0` = off; idle solo requests always run unchunked). |
| `SID_SCHED_CHUNK_SHORT_PREEMPT` | `true` | Reserve mid-chunk token budget via `SchedulePolicy.shortest_prefill_chunk_limit` so urgent short SID requests complete alongside a continuing long chunk. |
| `SID_SCHED_WAIT_BUDGET_MS` | `18.43` | Wait-budget guard `W` (`ms`, typically `(L - P99_low) / 2` or `L / 4`). |
| `SID_SCHED_ENABLE_WAIT_BUDGET` | `true` | Enforce wait-budget override `W` (`1` = Online SLA mode; `0` = Offline max-throughput wave mode). |
| `SID_SCHED_FINISH_RATIO` | `0.5` | Fraction of active beam rows with `rem_steps == 1` (`D3`) that triggers 1-step drain deferral. |
| `SID_SCHED_SOFT_CAP_ROWS` | `768` | Active beam row threshold at or above which decode is treated as saturated. |
| `SID_SCHED_MAX_GRAPH_ROWS` | `0` | Explicit max beam-graph row cap (`0` = auto-detect from `BeamDecodeCudaGraphRunner`). |
| `SID_SCHED_ENABLE_AGING_SJF` | `true` | Enable prefix-cache-aware starvation-safe aging SJF on pure-SID waiting queues in `graph_guard` mode. |
| `SID_SCHED_AGING_TOK_PER_MS` | `96.0` | Aging slope (`tokens/ms`) so long prompts overtake fresh short prompts after `~W`. |
| `SID_SCHED_COST_TABLE_JSON` | `""` | Optional JSON string or file path overriding calibrated decode step costs (`ms`). |
| `SID_SCHED_RESET_ON_READ` | `false` | Reset telemetry counters after `GET /server_info` reads internal state. |
