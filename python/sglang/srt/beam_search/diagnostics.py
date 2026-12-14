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
"""Opt-in, coordinator-local diagnostics for trie beam search.

Model graph counters cover all-beam forwards only. Selection counts cover
individual trie groups, including those in mixed batches. A dump snapshots
selection inputs independently, so it does not disable graph replay.
The reset-on-read switch alone enables counters without traces or dumps.
Reset closes a measurement window without waiting for GPU events. Unfinished
spans are counted as discarded and never attributed to a later window.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence
from uuid import uuid4
from weakref import WeakKeyDictionary

import torch

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.beam_search.batch_tail import BeamTail
    from sglang.srt.beam_search.beam_group import BeamGroup
    from sglang.srt.beam_search.first_level_opt import FusedPrefillPlan
    from sglang.srt.beam_search.selection_cuda_graph import TrieSelectionGraphCache
    from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


class BeamDiagnostics:
    @classmethod
    def from_env(
        cls, trie: BeamTrieConstraint, mode: str, order: str
    ) -> Optional[BeamDiagnostics]:
        trace = envs.SGLANG_BEAM_TRACE_DIAGNOSTICS.get()
        directory = envs.SGLANG_BEAM_DIAGNOSTIC_DUMP_DIR.get()
        reset_on_read = envs.SGLANG_BEAM_RESET_TELEMETRY_ON_READ.get()
        if not trace and not directory and not reset_on_read:
            return None
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        return cls(
            trie,
            mode=mode,
            order=order,
            trace=trace,
            directory=directory,
            rank=rank,
            reset_on_read=reset_on_read,
        )

    def __init__(
        self,
        trie: BeamTrieConstraint,
        *,
        mode: str,
        order: str,
        trace: bool,
        directory: str,
        rank: int,
        reset_on_read: bool,
    ):
        self.trie = trie
        self.trace = trace
        self.directory = Path(directory) if directory else None
        self.rank = rank
        self.mode = mode
        self.reset_on_read = reset_on_read
        self.root_order = order
        self._bundles: WeakKeyDictionary[BeamGroup, dict] = WeakKeyDictionary()
        self._reset(captures=0, replays=0)

    def _reset(self, *, captures: int, replays: int) -> None:
        self.counts: Counter[str] = Counter()
        self.decode_shape_hist: Counter[str] = Counter()
        self.max_decode_batch_rows = 0
        self.max_prefill_batch_tokens = 0
        self._trace_events: list[dict] = []
        self._pending: list[tuple[dict, torch.cuda.Event, torch.cuda.Event]] = []
        self._captures = captures
        self._replays = replays

    def snapshot(
        self,
        cache: Optional[TrieSelectionGraphCache] = None,
        *,
        reset_after: bool = False,
    ) -> dict:
        """Poll completed events. Explicit resets close only this collector's window."""
        pending = []
        for event, start, end in self._pending:
            if end.query():
                event["gpu_ms"] = round(start.elapsed_time(end), 4)
                self._trace_events.append(event)
            else:
                pending.append((event, start, end))
        self._pending = pending
        captures = 0 if cache is None else cache.captures
        replays = 0 if cache is None else cache.replays
        result = {
            "mode": self.mode,
            "root_order": self.root_order,
            "rank": self.rank,
            "counts": dict(self.counts),
            "decode_shape_hist": dict(self.decode_shape_hist),
            "max_decode_batch_rows": self.max_decode_batch_rows,
            "max_prefill_batch_tokens": self.max_prefill_batch_tokens,
            "selection_graph_captures": captures - self._captures,
            "selection_graph_replays": replays - self._replays,
            "trace_events": list(self._trace_events),
            "pending_gpu_spans": len(pending),
            "discarded_gpu_spans": len(pending) if reset_after else 0,
        }
        if reset_after:
            self._reset(captures=captures, replays=replays)
        return result

    @contextmanager
    def span(self, batch: ScheduleBatch, name: str):
        event = {}
        if (
            not self.trace
            or torch.device(batch.device).type != "cuda"
            or len(self._pending) + len(self._trace_events) >= 4096
        ):
            yield event
            return
        event.update(
            span=name,
            fused=batch.qrp_fused_prefill_plan is not None,
            rids=[str(r.rid) for r in batch.reqs if r.beam_group is not None],
            depths=[
                r.beam_group.num_generated
                for r in batch.reqs
                if r.beam_group is not None
            ],
        )
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.nvtx.range(name):
            start.record()
            yield event
            end.record()
        self._pending.append((event, start, end))

    def record_forward(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        event: dict,
    ) -> None:
        if forward_batch.forward_mode.is_decode():
            stage, unit = "decode", "rows"
            size = int(forward_batch.batch_size)
        else:
            stage, unit = "prefill", "tokens"
            size = (
                len(forward_batch.input_ids)
                if forward_batch.input_ids is not None
                else 0
            )
            self.max_prefill_batch_tokens = max(self.max_prefill_batch_tokens, size)
        event.update(
            stage=stage, rows_or_tokens=size, can_run_cuda_graph=bool(can_run_graph)
        )
        self.counts[f"model.{stage}.batches"] += 1
        self.counts[f"model.{stage}.{unit}"] += size
        path = "graph_hits" if can_run_graph else "eager_fallbacks"
        self.counts[f"model.{stage}.{path}"] += 1

    def record_packing(self, req: Req, started: float) -> None:
        if len(self._trace_events) + len(self._pending) >= 4096:
            return
        stats = req.time_stats
        wait, start = stats.wait_queue_entry_time, stats.forward_entry_time
        self._trace_events.append(
            {
                "span": "request_host_breakdown",
                "rid": str(req.rid),
                "prompt_len": len(req.origin_input_ids),
                "num_return": req.beam_group.num_return,
                "queue_wait_ms": round(max(0.0, start - wait) * 1000, 4)
                if start and wait
                else None,
                "pack_beam_output_ms": round((time.perf_counter() - started) * 1000, 4),
            }
        )

    def record_fused_batch(self, plan: FusedPrefillPlan) -> None:
        self.counts["prefill.fused.batches"] += 1
        self.counts["prefill.fused.prompt_tokens"] += plan.prompt_num_tokens
        self.counts["prefill.fused.branch_tokens"] += plan.branch_num_tokens
        self.counts["prefill.fused.output_positions"] += plan.projected_output_rows
        self.counts["prefill.fused.pruned_normalizer_rows"] += (
            len(plan.entries) + plan.branch_num_tokens - plan.projected_output_rows
        )

    def record_decode_batch(self, tail: BeamTail) -> None:
        groups = [0, 0, 0]
        rows = [0, 0, 0]
        for entry in tail.entries:
            depth = entry.group.num_generated
            if not entry.group.retired and depth in (1, 2):
                groups[depth] += 1
                rows[depth] += 1 + entry.end - entry.start
        for depth in (1, 2):
            self.counts[f"d{depth + 1}.decode_groups"] += groups[depth]
            self.counts[f"d{depth + 1}.model_input_rows"] += rows[depth]
        key = f"G2={groups[1]}({rows[1]})+G3={groups[2]}({rows[2]})"
        self.decode_shape_hist[key] += 1
        self.max_decode_batch_rows = max(self.max_decode_batch_rows, sum(rows))

    def record_d1(self, group: BeamGroup, path: str) -> None:
        rows = group.frontier_cum_logprobs.numel()
        finite_rows = min(rows, self.trie.level_cardinalities[0])
        self.counts[f"prefill.{path}.reqs"] += 1
        self.counts["d1.finite_rows"] += finite_rows
        self.counts["d1.neginf_pad_rows"] += rows - finite_rows
        if self.directory is None or group.trie_prefix_codes is None:
            return
        scores = group.frontier_cum_logprobs.detach().cpu()
        prefixes = group.trie_prefix_codes.detach().cpu()
        finite = torch.isfinite(scores)
        self._bundles[group] = {
            "rid": str(group.leader.rid),
            "prompt_len": group.prompt_len,
            "beam_width": group.beam_width,
            "mode": self.mode,
            "root_order": self.root_order,
            "rank": self.rank,
            "d1_path": path,
            "d1_logprobs": scores[finite],
            "d1_tokens": prefixes[finite, 0]
            + self.trie.config.token_start_for_depth(0),
            "d1_num_finite": int(finite.sum()),
            "d1_num_neginf": int((~finite).sum()),
            "d1_frontier_cum_logprobs": scores,
            "d1_prefix_codes": prefixes,
        }

    def before_selection(
        self,
        group: BeamGroup,
        pieces: Sequence[torch.Tensor],
        normalizers: Optional[Sequence[torch.Tensor]],
    ) -> None:
        bundle = self._bundles.get(group)
        if bundle is None:
            return
        depth = group.num_generated
        # Retain the active codebook and full-vocabulary normalization. Saving
        # the entire dense vocabulary would cost gigabytes per wide beam.
        size = self.trie.config.codebook_size
        if normalizers is None:
            start = self.trie.config.token_start_for_depth(depth)
            logits = [p[:, start : start + size] for p in pieces]
            lse = [p.float().logsumexp(-1) for p in pieces]
            normalizers = [torch.stack((v, torch.zeros_like(v)), dim=1) for v in lse]
        else:
            logits = pieces
        bundle[f"raw_step{depth}_logits"] = torch.cat(
            [p.detach().cpu() for p in logits]
        )
        bundle[f"raw_step{depth}_normalizer"] = torch.cat(
            [n.detach().cpu() for n in normalizers]
        )
        if depth == 1:
            self._record_d2_frontier(group, bundle)

    def _record_d2_frontier(self, group: BeamGroup, bundle: dict) -> None:
        # W+1 can be a single parent's (W+1)-th child. Enumerate the full
        # frontier from the snapshot, independently of the selector's top-W.
        logits = bundle["raw_step1_logits"].float()
        norm = bundle["raw_step1_normalizer"].float()
        cumulative = bundle["d1_frontier_cum_logprobs"][:, None] + (
            (logits - norm[:, :1]) - norm[:, 1:]
        )
        mask = self.trie.valid_child_mask(group.trie_prefix_codes, depth=1).cpu()
        parents, children = torch.where(mask & torch.isfinite(cumulative))
        scores = cumulative[parents, children]
        width = group.beam_width
        ranks = scores.topk(min(width + 1, scores.numel())).values
        bundle.update(
            d2_all_valid_a_tokens=bundle["d1_prefix_codes"][parents, 0]
            + self.trie.config.token_start_for_depth(0),
            d2_all_valid_b_tokens=children + self.trie.config.token_start_for_depth(1),
            d2_all_valid_cum_scores=scores,
            d2_num_valid_pairs=scores.numel(),
            d2_rank_w_score=float(ranks[width - 1]) if ranks.numel() >= width else None,
            d2_rank_w_plus_1_score=float(ranks[width])
            if ranks.numel() > width
            else None,
            d2_gap_w_w_plus_1=float(ranks[width - 1] - ranks[width])
            if ranks.numel() > width
            else None,
        )

    def after_selection(self, group: BeamGroup, path: str) -> None:
        depth = group.num_generated
        if path == "fused":
            self.counts["d2.fused_in_prefill.reqs"] += 1
        self.counts[f"selection.d{depth}.{path}"] += 1
        bundle = self._bundles.get(group)
        if bundle is None:
            return
        bundle[f"d{depth}_selection_path"] = path
        if depth == 2:
            sel = group.last_staged_selection()
            bundle.update(
                d2_selected_b_tokens=sel.next_tokens.detach().cpu(),
                d2_selected_parent_idx=sel.parent_idx.detach().cpu(),
                d2_selected_cum_logprobs=sel.new_cum_logprobs.detach().cpu(),
                d2_selected_prefix_codes=group.trie_prefix_codes.detach().cpu(),
            )

    def finish(self, group: BeamGroup) -> None:
        bundle = self._bundles.pop(group, None)
        if bundle is None or not group.final_results:
            return
        bundle.update(
            d3_final_tokens=[list(r.tokens) for r in group.final_results],
            d3_final_cum_logprobs=[float(r.cum_logprob) for r in group.final_results],
            d3_final_beam_scores=[float(r.beam_score) for r in group.final_results],
            length_penalty=float(group.length_penalty),
            num_committed=int(group.num_committed),
        )
        # RID can be reused and is client supplied. Each group publishes one
        # independent file. No existing path is read or deserialized.
        path = self.directory / f"beam-rank{self.rank}-{uuid4().hex}.pt"
        temporary = path.with_suffix(".tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with temporary.open("xb") as stream:
                torch.save(bundle, stream)
            temporary.replace(path)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Failed to save beam diagnostics at %s: %s", path, exc)
            self.counts["dump.failures"] += 1
            try:
                temporary.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
