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
"""First-level physical-row compression (Arm B) and fused-prefill sibling
branching (Arm C) for trie-conditioned SID beam search, plus zero-overhead
counter telemetry and diagnostic trace hooks."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import async_h2d, is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.beam_search.beam_group import BeamGroup
    from sglang.srt.beam_search.coordinator import BeamCoordinator
    from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


class FusedPrefillRequestEntry(msgspec.Struct, frozen=True):
    req_idx: int
    prompt_len: int
    prefix_len: int
    prompt_extend_len: int
    prompt_q_start: int
    prompt_q_end: int
    branch_q_start: int
    branch_q_end: int
    num_branches: int
    beam_width: int = 0
    kept_branches: int = 0


class FusedPrefillPlan(msgspec.Struct):
    entries: List[FusedPrefillRequestEntry]
    prompt_num_tokens: int
    branch_num_tokens: int
    total_num_tokens: int
    root_codes: torch.Tensor
    root_tokens: torch.Tensor
    prompt_last_indices: torch.Tensor
    logits_select_indices: torch.Tensor
    trie_levels: torch.Tensor
    prompt_cache_seqlens_int32: torch.Tensor
    prompt_cu_seqlens_q: torch.Tensor
    prompt_cu_seqlens_k: torch.Tensor
    prompt_max_seqlen_q: int
    prompt_max_seqlen_k: int
    prompt_page_table: torch.Tensor
    branch_row_indices: torch.Tensor
    branch_context_slots: torch.Tensor
    branch_context_cu_seqlens: torch.Tensor
    branch_decode_slots: torch.Tensor
    branch_decode_lens: torch.Tensor
    prune_before_lm_head: bool = False
    projected_output_rows: int = 0
    selected_branch_indices: Optional[List[torch.Tensor]] = None


class QrpExperimentTelemetry:
    """Process-local counters for execution-path verification without per-step sync."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.counts: Counter[str] = Counter()
        self.decode_shape_hist: Counter[str] = Counter()
        self.prefill_shape_hist: Counter[str] = Counter()
        self.max_active_member_rows: int = 0
        self.max_decode_batch_rows: int = 0
        self.max_prefill_batch_tokens: int = 0
        self.trace_events: List[Dict[str, Any]] = []
        self._pending_gpu_events: List[Tuple[Dict[str, Any], Any, Any]] = []

    def record_gpu_span(
        self, meta: Dict[str, Any], start_ev: Any, end_ev: Any
    ) -> None:
        if len(self._pending_gpu_events) < 2048:
            self._pending_gpu_events.append((meta, start_ev, end_ev))

    def record_trace(self, event: Dict[str, Any]) -> None:
        if not envs.SGLANG_BEAM_TRACE_DIAGNOSTICS.get():
            return
        if len(self.trace_events) < 4096:
            self.trace_events.append(event)

    def _drain_gpu_spans(self) -> None:
        if not self._pending_gpu_events:
            return
        torch.cuda.synchronize()
        for meta, s_ev, e_ev in self._pending_gpu_events:
            entry = dict(meta)
            entry["gpu_ms"] = round(float(s_ev.elapsed_time(e_ev)), 4)
            if len(self.trace_events) < 4096:
                self.trace_events.append(entry)
        self._pending_gpu_events.clear()

    def snapshot(self, *, reset_after: bool = False) -> Dict[str, Any]:
        if envs.SGLANG_BEAM_TRACE_DIAGNOSTICS.get():
            self._drain_gpu_spans()
        peak_mem_bytes = (
            int(torch.cuda.max_memory_allocated())
            if torch.cuda.is_available()
            else 0
        )
        reserved_mem_bytes = (
            int(torch.cuda.max_memory_reserved())
            if torch.cuda.is_available()
            else 0
        )
        out = {
            "mode": first_level_mode(),
            "root_order": envs.SGLANG_BEAM_ROOT_ORDER.get(),
            "counts": dict(self.counts),
            "decode_shape_hist": dict(self.decode_shape_hist),
            "prefill_shape_hist": dict(self.prefill_shape_hist),
            "max_active_member_rows": self.max_active_member_rows,
            "max_decode_batch_rows": self.max_decode_batch_rows,
            "max_prefill_batch_tokens": self.max_prefill_batch_tokens,
            "cuda_max_memory_allocated_bytes": peak_mem_bytes,
            "cuda_max_memory_reserved_bytes": reserved_mem_bytes,
            "trace_events": list(self.trace_events),
        }
        if reset_after:
            self.reset()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        return out


TELEMETRY = QrpExperimentTelemetry()


def first_level_mode() -> str:
    mode = (envs.SGLANG_BEAM_FIRST_LEVEL_MODE.get() or "native").strip().lower()
    if mode not in (
        "native",
        "compact_d2",
        "fused_prefill",
        "fused_prefill_pruned",
    ):
        raise ValueError(
            f"Unsupported SGLANG_BEAM_FIRST_LEVEL_MODE={mode!r}; "
            "expected 'native', 'compact_d2', 'fused_prefill', or 'fused_prefill_pruned'."
        )
    return mode


def is_compact_d2_enabled(trie_constraint: Optional[BeamTrieConstraint]) -> bool:
    return trie_constraint is not None and first_level_mode() == "compact_d2"


def is_fused_prefill_enabled(trie_constraint: Optional[BeamTrieConstraint]) -> bool:
    return trie_constraint is not None and first_level_mode() in (
        "fused_prefill",
        "fused_prefill_pruned",
    )


def is_fused_prefill_pruned_enabled(
    trie_constraint: Optional[BeamTrieConstraint],
) -> bool:
    return trie_constraint is not None and first_level_mode() == "fused_prefill_pruned"


def preprune_fused_hidden_states_before_lm_head(
    pruned_states: torch.Tensor,
    plan: FusedPrefillPlan,
    weight: torch.Tensor,
    token_start: int,
    codebook_size: int,
    project: Any,
    transform: Any,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    # Full-vocab logsumexp is a per-request constant at P-1, so raw root logits
    # preserve exact top-W root order while skipping (R - W) normalizer rows.
    bs = len(plan.entries)
    num_branches = plan.entries[0].num_branches
    stride = 1 + num_branches
    root_rows = torch.arange(
        0, bs * stride, stride, dtype=torch.int64, device=pruned_states.device
    )
    root_hidden = pruned_states[root_rows]
    root_weight = weight[token_start : token_start + codebook_size]
    root_codebook_logits = transform(project(root_hidden, root_weight)).float()
    cand_logits = root_codebook_logits[:, plan.root_codes]

    keep_indices_parts: List[torch.Tensor] = []
    levels_parts: List[torch.Tensor] = []
    selected_branch_indices: List[torch.Tensor] = []
    zero_one = torch.zeros(1, dtype=torch.int64, device=pruned_states.device)

    for i, entry in enumerate(plan.entries):
        row_base = i * stride
        kept = entry.kept_branches
        if kept < num_branches:
            _, top_idx = torch.topk(cand_logits[i], kept, dim=-1, sorted=True)
        else:
            top_idx = torch.arange(
                num_branches, dtype=torch.int64, device=pruned_states.device
            )
        selected_branch_indices.append(top_idx)
        keep_indices_parts.append(
            torch.cat([zero_one + row_base, (row_base + 1) + top_idx])
        )
        levels_parts.append(
            torch.cat(
                [
                    zero_one,
                    torch.ones(kept, dtype=torch.int64, device=pruned_states.device),
                ]
            )
        )

    keep_idx = torch.cat(keep_indices_parts)
    new_levels = torch.cat(levels_parts)
    return pruned_states[keep_idx], new_levels, selected_branch_indices


def ordered_valid_root_codes(trie_constraint: BeamTrieConstraint) -> torch.Tensor:
    """Valid depth-0 codebook indices [R] on device, ordered per SGLANG_BEAM_ROOT_ORDER."""
    codes = torch.nonzero(trie_constraint.root_mask, as_tuple=False).squeeze(-1)
    order = (envs.SGLANG_BEAM_ROOT_ORDER.get() or "sorted").strip().lower()
    if order == "sorted":
        return codes
    if order == "reverse":
        return codes.flip(0)
    if order.startswith("perm:"):
        seed = int(order.split(":", 1)[1])
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        perm = torch.randperm(codes.numel(), generator=gen).to(codes.device)
        return codes[perm]
    raise ValueError(f"Unsupported SGLANG_BEAM_ROOT_ORDER={order!r}")


def root_logprobs_for_codes(
    trie_constraint: BeamTrieConstraint,
    piece: torch.Tensor,
    root_codes: torch.Tensor,
    normalizer: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract exact full-vocabulary logprobs for deterministic valid root codes [R].

    Preserves Arm A's exact normalizer subtraction without sorting by score or
    padding with -inf rows.
    """
    assert piece.shape[0] == 1, f"Expected 1 leader prefill row, got {piece.shape}"
    size = trie_constraint.config.codebook_size
    token_start = trie_constraint.config.token_start_for_depth(0)
    x = piece.float()
    compact = x.shape[1] == size
    if compact:
        if normalizer is None or normalizer.shape != (1, 2):
            raise ValueError("Compact root logits require [1, 2] normalizer")
        code_logits = x[0, root_codes]
        logprobs = (code_logits - normalizer[0, 0].float()) - normalizer[0, 1].float()
    else:
        code_logits = x[0, token_start : token_start + size][root_codes]
        lse = torch.logsumexp(x[0], dim=-1)
        logprobs = code_logits - lse
    tokens = root_codes + token_start
    return logprobs, tokens


def should_fuse_prefill_batch(
    batch: ScheduleBatch,
    trie_constraint: Optional[BeamTrieConstraint],
) -> bool:
    """Whether this extend batch runs Arm C's fused prompt + sibling-branch forward."""
    if not is_fused_prefill_enabled(trie_constraint):
        return False
    if not batch.forward_mode.is_extend() or batch.forward_mode.is_mixed():
        return False
    if not batch.reqs or batch.return_logprob or batch.input_embeds is not None:
        return False
    if any(
        req.beam_group is None
        or req.beam_group.num_generated > 0
        or not req.extend_is_final
        or req.is_retracted
        or req.finished()
        or req.beam_group.max_new_tokens < 2
        for req in batch.reqs
    ):
        return False
    return True


def augment_schedule_batch_for_fused_prefill(
    batch: ScheduleBatch,
    trie_constraint: BeamTrieConstraint,
) -> None:
    """Append R sibling first-code tokens per request onto a freshly prepared
    ScheduleBatch so a single decoder forward computes prompt + sibling branches
    without writing branches into RadixCache or changing req.origin_input_ids.
    """
    from sglang.srt.mem_cache.allocation import alloc_token_slots

    root_codes = ordered_valid_root_codes(trie_constraint)
    num_branches = int(root_codes.numel())
    token_start = trie_constraint.config.token_start_for_depth(0)
    root_tokens_cpu = (root_codes + token_start).to("cpu", dtype=torch.int64)

    bs = len(batch.reqs)
    prompt_extend_lens = list(batch.extend_lens)
    prompt_seq_lens = batch.seq_lens_cpu.tolist()
    prefix_lens = list(batch.prefix_lens)
    prompt_num_tokens = int(batch.extend_num_tokens)
    branch_num_tokens = bs * num_branches
    total_num_tokens = prompt_num_tokens + branch_num_tokens

    # Allocate R private KV slots per request for the sibling branches at logical
    # position P. Do NOT advance req.kv.kv_allocated_len yet: the prompt uses
    # [0, P), and select_leader_prefill binds the 1,800 D2 survivors into
    # req_to_token[:, P] at the relay point.
    branch_cache_loc = alloc_token_slots(batch.tree_cache, branch_num_tokens)

    pin = is_pin_memory_available(batch.device)
    branch_input_ids_cpu = root_tokens_cpu.repeat(bs)
    if batch.prefill_input_ids_cpu is not None:
        combined_cpu = torch.cat([batch.prefill_input_ids_cpu, branch_input_ids_cpu])
        if pin:
            combined_cpu = combined_cpu.pin_memory()
        batch.prefill_input_ids_cpu = combined_cpu
    elif batch.input_ids is not None:
        batch.input_ids = torch.cat(
            [
                batch.input_ids,
                branch_input_ids_cpu.to(batch.device, non_blocking=True),
            ]
        )

    batch.out_cache_loc = torch.cat([batch.out_cache_loc, branch_cache_loc])
    batch.extend_num_tokens = total_num_tokens

    prune_before_lm_head = is_fused_prefill_pruned_enabled(trie_constraint)
    entries: List[FusedPrefillRequestEntry] = []
    p_cursor = 0
    b_cursor = prompt_num_tokens
    last_indices_cpu: List[int] = []
    select_indices_cpu: List[int] = []
    trie_levels_cpu: List[int] = []
    positions_parts: List[torch.Tensor] = []
    projected_output_rows = 0

    for i in range(bs):
        ext_len = int(prompt_extend_lens[i])
        p_len = int(prompt_seq_lens[i])
        pre_len = int(prefix_lens[i])
        bw = int(batch.reqs[i].beam_group.beam_width)
        kept = min(num_branches, bw) if prune_before_lm_head else num_branches
        projected_output_rows += 1 + kept
        entries.append(
            FusedPrefillRequestEntry(
                req_idx=i,
                prompt_len=p_len,
                prefix_len=pre_len,
                prompt_extend_len=ext_len,
                prompt_q_start=p_cursor,
                prompt_q_end=p_cursor + ext_len,
                branch_q_start=b_cursor,
                branch_q_end=b_cursor + num_branches,
                num_branches=num_branches,
                beam_width=bw,
                kept_branches=kept,
            )
        )
        prompt_last = p_cursor + ext_len - 1
        last_indices_cpu.append(prompt_last)
        select_indices_cpu.append(prompt_last)
        select_indices_cpu.extend(range(b_cursor, b_cursor + num_branches))
        trie_levels_cpu.append(0)
        trie_levels_cpu.extend([1] * num_branches)

        positions_parts.append(
            torch.arange(pre_len, p_len, dtype=torch.int64, device=batch.device)
        )
        p_cursor += ext_len
        b_cursor += num_branches

    for i in range(bs):
        p_len = int(prompt_seq_lens[i])
        positions_parts.append(
            torch.full(
                (num_branches,), p_len, dtype=torch.int64, device=batch.device
            )
        )

    device = batch.device
    req_to_token = batch.req_to_token_pool.req_to_token
    max_p_len = max(prompt_seq_lens)
    prompt_page_table = req_to_token[batch.req_pool_indices, :max_p_len].to(torch.int32)
    prompt_cache_seqlens = async_h2d(
        prompt_seq_lens, dtype=torch.int32, device=device
    )
    prompt_cu_q = async_h2d(
        [0] + list(torch.cumsum(torch.tensor(prompt_extend_lens), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    prompt_cu_k = async_h2d(
        [0] + list(torch.cumsum(torch.tensor(prompt_seq_lens), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )

    context_parts = [
        req_to_token[batch.req_pool_indices[i], : prompt_seq_lens[i]]
        .reshape(-1)
        .to(torch.int32)
        for i in range(bs)
    ]
    branch_context_cu = async_h2d(
        [0] + list(torch.cumsum(torch.tensor(prompt_seq_lens), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    branch_row_indices = torch.arange(
        branch_num_tokens, dtype=torch.int32, device=device
    ).view(bs, num_branches)
    branch_decode_slots = branch_cache_loc.to(torch.int32).view(bs, num_branches)
    branch_decode_lens = torch.ones(bs, dtype=torch.int32, device=device)

    plan = FusedPrefillPlan(
        entries=entries,
        prompt_num_tokens=prompt_num_tokens,
        branch_num_tokens=branch_num_tokens,
        total_num_tokens=total_num_tokens,
        root_codes=root_codes,
        root_tokens=(root_codes + token_start).to(torch.int64),
        prompt_last_indices=async_h2d(
            last_indices_cpu, dtype=torch.int64, device=device
        ),
        logits_select_indices=async_h2d(
            select_indices_cpu, dtype=torch.int64, device=device
        ),
        trie_levels=async_h2d(trie_levels_cpu, dtype=torch.int64, device=device),
        prompt_cache_seqlens_int32=prompt_cache_seqlens,
        prompt_cu_seqlens_q=prompt_cu_q,
        prompt_cu_seqlens_k=prompt_cu_k,
        prompt_max_seqlen_q=max(prompt_extend_lens),
        prompt_max_seqlen_k=max_p_len,
        prompt_page_table=prompt_page_table,
        branch_row_indices=branch_row_indices,
        branch_context_slots=torch.cat(context_parts),
        branch_context_cu_seqlens=branch_context_cu,
        branch_decode_slots=branch_decode_slots,
        branch_decode_lens=branch_decode_lens,
        prune_before_lm_head=prune_before_lm_head,
        projected_output_rows=projected_output_rows,
    )
    batch.qrp_fused_prefill_plan = plan
    batch.qrp_fused_positions = torch.cat(positions_parts)
    batch.qrp_branch_cache_loc = branch_cache_loc

    TELEMETRY.counts["prefill.fused.batches"] += 1
    TELEMETRY.counts["prefill.fused.reqs"] += bs
    TELEMETRY.counts["prefill.fused.prompt_tokens"] += prompt_num_tokens
    TELEMETRY.counts["prefill.fused.branch_tokens"] += branch_num_tokens
    TELEMETRY.counts["prefill.fused.output_positions"] += projected_output_rows
    if prune_before_lm_head:
        TELEMETRY.counts["prefill.fused.pruned_normalizer_rows"] += (
            bs * (1 + num_branches) - projected_output_rows
        )
    TELEMETRY.max_prefill_batch_tokens = max(
        TELEMETRY.max_prefill_batch_tokens, total_num_tokens
    )
