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
"""Replay trie selection math while retaining request-owned active state."""

from __future__ import annotations

from collections import OrderedDict
from itertools import accumulate
from typing import TYPE_CHECKING, Sequence

import msgspec
import torch

from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.joint_select import FinalSelect, SelectResult

if TYPE_CHECKING:
    from sglang.srt.beam_search.coordinator import BeamCoordinator
    from sglang.srt.beam_search.mega_selection import MegaBeamSelector, MegaSelectStep


def _capture(execute, *, warmup=None):
    warmup = warmup or execute
    caller = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(caller)
    with torch.cuda.stream(side):
        warmup()
        warmup()
    caller.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        execute()
    caller.wait_stream(side)
    return graph


class _CapturedSelection:
    is_mega = False

    def __init__(
        self,
        coordinator: BeamCoordinator,
        group: BeamGroup,
        pieces: Sequence[torch.Tensor],
        normalizers: Sequence[torch.Tensor],
    ):
        self.final = group.next_step_is_final()
        depth = group.num_generated
        self.pieces = [part.clone() for part in pieces]
        self.normalizers = [part.clone() for part in normalizers]
        self.prefix = group.trie_prefix_codes.clone()
        self.cumulative = group.frontier_cum_logprobs.clone()
        scratch = BeamGroup(
            beam_width=group.beam_width,
            max_new_tokens=group.max_new_tokens,
            device=pieces[0].device,
            device_history=True,
        )

        def execute():
            scratch.num_generated = depth
            scratch.frontier_cum_logprobs = self.cumulative
            scratch.trie_prefix_codes = self.prefix
            scratch.clear_staged()
            values, tokens = coordinator.group_topk_logprobs(
                scratch, self.pieces, self.normalizers
            )
            coordinator.select_group(scratch, values, tokens, 0)
            self.selection = scratch.last_staged_selection()
            self.next_prefix = scratch.trie_prefix_codes

        self.graph = _capture(execute)

    def replay(self, group, pieces, normalizers, tick):
        from sglang.kernels.ops.sampling.beam_selection import snapshot_selection

        for target, source in zip(self.pieces, pieces, strict=True):
            target.copy_(source)
        for target, source in zip(self.normalizers, normalizers, strict=True):
            target.copy_(source)
        self.prefix.copy_(group.trie_prefix_codes)
        self.cumulative.copy_(group.frontier_cum_logprobs)
        self.graph.replay()
        result = self.selection
        ids, scores, prefix = snapshot_selection(
            result.tokens if self.final else result.next_tokens,
            result.parent_idx,
            result.cum_logprobs if self.final else result.new_cum_logprobs,
            None if self.final else self.next_prefix,
        )
        if self.final:
            group.advance_final_frontier(
                FinalSelect(tokens=ids[0], parent_idx=ids[1], cum_logprobs=scores),
                tick,
            )
            return ids[0], None
        # No-stop trie groups ignore finished outputs. These arrays remain
        # immutable zeros; active state above is independently owned.
        group.advance_frontier(
            SelectResult(
                next_tokens=ids[0],
                parent_idx=ids[1],
                new_cum_logprobs=scores,
                num_survivors=result.num_survivors,
                fin_tokens=result.fin_tokens,
                fin_parent_idx=result.fin_parent_idx,
                fin_cum_logprobs=result.fin_cum_logprobs,
                num_finished=result.num_finished,
            ),
            tick,
        )
        group.trie_prefix_codes = prefix
        return ids[0], ids[1]


def _pack(target, parts):
    if len(parts) == 1:
        target.copy_(parts[0])
    else:
        torch.cat(parts, out=target)


def _model_output_key(capture, widths):
    # BeamTail entries are ordered, with contiguous member slices. A bucket
    # that covers every leader and member already has the packed layout.
    if not capture.is_graph_output or len(widths) != capture.leader_logits.size(0):
        return None
    if capture.tail_logits.size(0) != sum(widths) - len(widths):
        return None
    views = (
        capture.leader_logits,
        capture.tail_logits,
        capture.leader_normalizer,
        capture.tail_normalizer,
    )
    if not all(t.is_contiguous() for t in views):
        return None
    if (
        capture.leader_normalizer.dtype != torch.float32
        or capture.tail_normalizer.dtype != torch.float32
    ):
        return None
    # A recapture or a different graph variant can change pointers without
    # changing batch shape. data_ptr includes the offset of each view.
    return tuple((t.data_ptr(), t.shape, t.dtype) for t in views)


class _CapturedMegaSelection:
    """One decode bucket with borrowed model outputs or private staging buffers."""

    is_mega = True

    def __init__(
        self,
        selector: MegaBeamSelector,
        step: MegaSelectStep,
        widths,
        capture,
        req_to_token,
        direct: bool,
    ):
        from sglang.kernels.ops.sampling.mega_beam_select import TrieWorkspacePool

        device = capture.leader_logits.device
        count, total = len(widths), sum(widths)
        self.leader_rows = list(range(count))
        self.tail_starts = list(accumulate((w - 1 for w in widths), initial=0))[:-1]
        self.direct = direct
        if direct:
            # Retain the views whose addresses the graph records. The forward
            # stream orders selection before the next model replay. All four
            # inputs are read-only, including during scratch KV warmup.
            self.leaders = capture.leader_logits
            self.tails = capture.tail_logits
            self.leader_norm = capture.leader_normalizer
            self.tail_norm = capture.tail_normalizer
        else:
            self.leaders = capture.leader_logits.new_zeros(
                (count, capture.leader_logits.size(1))
            )
            self.tails = self.leaders.new_zeros((total - count, self.leaders.size(1)))
            self.leader_norm = capture.leader_normalizer.new_zeros(
                (count, capture.leader_normalizer.size(1))
            )
            self.tail_norm = self.leader_norm.new_zeros(
                (total - count, self.leader_norm.size(1))
            )
        self.prefix = torch.zeros((total, step.depth), device=device, dtype=torch.int64)
        self.cumulative = torch.zeros(total, device=device, dtype=torch.float32)
        self.workspace = TrieWorkspacePool(device, static_descriptors=True)
        # Never warm up on live rows. A parent permutation applied twice would
        # silently destroy the original KV mapping before its first replay.
        self.req_to_token = req_to_token
        self.kv_rows = scratch = None
        if step.kv_len > 0:
            self.kv_rows = torch.arange(total, device=device, dtype=torch.int64)
            scratch = req_to_token.new_zeros((total, step.kv_len))

        def execute(table):
            self.output = selector.select_flat(
                step,
                beam_widths=widths,
                cum_logprobs=self.cumulative,
                prefix_codes=self.prefix,
                leader_logits=self.leaders,
                leader_normalizer=self.leader_norm,
                leader_rows=self.leader_rows,
                tail_logits=self.tails,
                tail_normalizer=self.tail_norm,
                tail_starts=self.tail_starts,
                req_to_token=table,
                all_rows=self.kv_rows,
                kv_starts=None,
                workspace=self.workspace,
            )

        # Allocate persistent descriptors on the replay stream. Capture records
        # the actual pool pointer but does not run the remap until replay.
        execute(scratch)
        self.graph = _capture(
            lambda: execute(self.req_to_token), warmup=lambda: execute(scratch)
        )

    def _stage_model_outputs(self, capture, leader_rows, tail_starts, groups):
        # Mixed steps and eager-only groups can leave gaps in the model output.
        # Pack those slices so the graph does not depend on scheduler positions.
        if (
            leader_rows == self.leader_rows
            and tail_starts == self.tail_starts
            and self.leaders.shape == capture.leader_logits.shape
            and self.tails.shape == capture.tail_logits.shape
        ):
            self.leaders.copy_(capture.leader_logits)
            self.tails.copy_(capture.tail_logits)
            self.leader_norm.copy_(capture.leader_normalizer)
            self.tail_norm.copy_(capture.tail_normalizer)
        else:
            leaders = [slice(i, i + 1) for i in leader_rows]
            tails = [
                slice(i, i + g.beam_width - 1) for i, g in zip(tail_starts, groups)
            ]
            _pack(self.leaders, [capture.leader_logits[s] for s in leaders])
            _pack(self.tails, [capture.tail_logits[s] for s in tails])
            _pack(self.leader_norm, [capture.leader_normalizer[s] for s in leaders])
            _pack(self.tail_norm, [capture.tail_normalizer[s] for s in tails])

    def replay(self, groups, capture, leader_rows, tail_starts, all_rows):
        from sglang.kernels.ops.sampling.beam_selection import snapshot_selection

        if not self.direct:
            self._stage_model_outputs(capture, leader_rows, tail_starts, groups)
        _pack(self.cumulative, [g.frontier_cum_logprobs for g in groups])
        _pack(self.prefix, [g.trie_prefix_codes for g in groups])
        if self.kv_rows is not None:
            self.kv_rows.copy_(all_rows)
            self.workspace.update_kv_starts([g.prompt_len for g in groups])
        self.graph.replay()

        # A later replay may run before the scheduler commits these selections
        # and reclaims orphans. Snapshot the whole batch once, then slice it.
        out = self.output
        ids, scores, prefix = snapshot_selection(
            out.tokens, out.parent_idx, out.cum_logprobs, out.prefix_codes
        )
        return msgspec.structs.replace(
            out,
            tokens=ids[0],
            parent_idx=ids[1],
            cum_logprobs=scores,
            prefix_codes=prefix,
            old_kv=out.old_kv.clone() if out.old_kv is not None else None,
            new_kv=out.new_kv.clone() if out.new_kv is not None else None,
        )


_MAX_CAPTURED_GRAPHS = 32


class TrieSelectionGraphCache:
    def __init__(self):
        self.graphs = OrderedDict()
        self.captures = 0
        self.replays = 0

    def select(self, coordinator, group, pieces, normalizers, tick):
        constraint = coordinator.trie_constraint
        if (
            constraint is None
            or not group.device_history
            or group.stop_token_ids.numel()
            or group.num_generated <= 0
            or len(pieces) != 2
            or not all(part.is_cuda for part in pieces)
            or normalizers is None
            or pieces[0].shape != (1, constraint.config.codebook_size)
            or pieces[1].shape
            != (group.beam_width - 1, constraint.config.codebook_size)
        ):
            return None

        def layout(tensor):
            return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)

        key = (
            pieces[0].device,
            torch.cuda.current_stream().cuda_stream,
            group.beam_width,
            group.num_generated,
            group.max_new_tokens,
            tuple(layout(part) for part in pieces),
            tuple(layout(part) for part in normalizers),
            layout(group.trie_prefix_codes),
            layout(group.frontier_cum_logprobs),
        )
        captured = self._get_or_capture(
            _CapturedSelection, key, coordinator, group, pieces, normalizers
        )
        selected = captured.replay(group, pieces, normalizers, tick)
        self.replays += 1
        return selected

    def select_batched(
        self,
        selector,
        step,
        groups,
        capture,
        leader_rows,
        tail_starts,
        req_to_token,
        all_rows,
    ):
        widths = tuple(g.beam_width for g in groups)
        logits, norm = capture.leader_logits, capture.leader_normalizer
        table = req_to_token if step.kv_len > 0 else None
        model_outputs = _model_output_key(capture, widths)
        key = (
            selector,
            step,
            widths,
            logits.device,
            torch.cuda.current_stream(logits.device).cuda_stream,
            logits.dtype,
            logits.size(1),
            norm.dtype,
            norm.size(1),
            model_outputs,
            None if table is None else (table.data_ptr(), table.shape, table.stride()),
        )
        captured = self._get_or_capture(
            _CapturedMegaSelection,
            key,
            selector,
            step,
            widths,
            capture,
            table,
            model_outputs is not None,
        )
        selected = captured.replay(groups, capture, leader_rows, tail_starts, all_rows)
        self.replays += 1
        return selector.group_results(step, groups, selected)

    def _get_or_capture(self, cls, signature, *args):
        key = (cls, signature)
        if key not in self.graphs:
            if len(self.graphs) >= _MAX_CAPTURED_GRAPHS:
                self.graphs.popitem(last=False)
            self.graphs[key] = cls(*args)
            self.captures += 1
        self.graphs.move_to_end(key)
        return self.graphs[key]
