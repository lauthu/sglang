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
branching (Arm C) for trie-conditioned SID beam search."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import async_h2d, is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
    from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
    from sglang.srt.managers.schedule_batch import ScheduleBatch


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
    beam_width: int
    kept_branches: int
    output_start: int = 0


class FusedPrefillPlan(msgspec.Struct, frozen=True):
    entries: List[FusedPrefillRequestEntry]
    prompt_num_tokens: int
    branch_num_tokens: int
    total_num_tokens: int
    root_codes: torch.Tensor
    config: TrieOutputHeadConfig
    positions: torch.Tensor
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


def preprune_fused_hidden_states_before_lm_head(
    pruned_states: torch.Tensor,
    plan: FusedPrefillPlan,
    weight: torch.Tensor,
    token_start: int,
    codebook_size: int,
    project: Any,
    transform: Any,
) -> Tuple[
    torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]], Optional[torch.Tensor]
]:
    if plan.projected_output_rows == pruned_states.shape[0]:
        return pruned_states, plan.trie_levels, None, None
    stride = 1 + plan.entries[0].num_branches
    root_weight = weight[token_start : token_start + codebook_size]
    root_logits = transform(project(pruned_states[::stride], root_weight)).float()
    rows, branches = select_fused_rows(plan, root_logits)
    return pruned_states[rows], plan.trie_levels[rows], branches, root_logits


def _rankable_roots(logits: torch.Tensor) -> torch.Tensor:
    # Keep masked-out codes strictly below even a score-dead legal root.
    # This sentinel is used only for indexing, never for cumulative scores.
    return logits.float().clamp_min(torch.finfo(torch.float32).min)


def select_fused_rows(plan: FusedPrefillPlan, root_logits: torch.Tensor):
    """Match native D1 topk on the masked codebook, even at a tied cutoff.

    Only after selecting logical codes do we map them to physical branches.
    Both compact projection and per-call dense fallback return this mapping.
    """
    count = len(plan.root_codes)
    physical = torch.arange(count, device=root_logits.device)
    inverse = physical.new_full((plan.config.codebook_size,), -1)
    inverse[plan.root_codes] = physical
    masked = _rankable_roots(root_logits).masked_fill(inverse < 0, -torch.inf)
    rows, branches = [], []
    for i, entry in enumerate(plan.entries):
        base = i * (1 + count)
        selected = physical
        if entry.kept_branches < count:
            codes = masked[i : i + 1].topk(entry.kept_branches, dim=-1).indices[0]
            selected = inverse[codes]
        branches.append(selected)
        rows.extend([physical[:1] + base, selected + base + 1])
    return torch.cat(rows), branches


def ordered_roots(trie: BeamTrieConstraint, order: str):
    """Cache the configured order per trie, including host-side input IDs."""
    if trie.root_order != order:
        codes = trie.root_codes_cpu
        if order == "reverse":
            codes = codes.flip(0)
        elif order.startswith("perm:"):
            generator = torch.Generator(device="cpu").manual_seed(int(order[5:]))
            codes = codes[torch.randperm(len(codes), generator=generator)]
        elif order != "sorted":
            raise ValueError(f"Unsupported SGLANG_BEAM_ROOT_ORDER={order!r}")
        trie.ordered_roots = (
            codes.to(trie.root_mask.device),
            codes + trie.config.token_start,
        )
        trie.root_order = order
    return trie.ordered_roots


def root_order() -> str:
    return (envs.SGLANG_BEAM_ROOT_ORDER.get() or "sorted").strip().lower()


def ordered_valid_root_codes(trie_constraint: BeamTrieConstraint) -> torch.Tensor:
    return ordered_roots(trie_constraint, root_order())[0]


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


def d2_parent_order(
    trie: BeamTrieConstraint,
    root_logits: torch.Tensor,
    codes: torch.Tensor,
    logprobs: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Logical D2 parent index -> physical row, independent of root permutation."""
    if len(codes) > width:
        # Joint search has no native pruning step. Use ascending logical code.
        return codes.argsort()
    if len(codes) < trie.level_cardinalities[0]:
        # C2 already gathered the masked D1 topk in order. Native's second
        # topk acts on the normalized scores and may reorder ties.
        return logprobs.topk(width).indices
    size = trie.config.codebook_size
    start = trie.config.token_start
    raw = (
        root_logits
        if root_logits.shape[1] == size
        else root_logits[:, start : start + size]
    )
    # Reproduce both native topks, including its -inf placeholders. Only
    # the R finite roots become physical parents.
    masked = _rankable_roots(raw).masked_fill(~trie.root_mask, -torch.inf)
    local = masked.topk(min(size, width), dim=-1).indices[0, : len(codes)]
    inverse = codes.new_zeros(size)
    inverse[codes] = torch.arange(len(codes), device=codes.device)
    physical = inverse[local]
    scores = torch.nn.functional.pad(
        _rankable_roots(logprobs[physical]), (0, width - len(codes)), value=-torch.inf
    )
    rank = scores.topk(width).indices[: len(codes)]
    return physical[rank]


def should_fuse_prefill_batch(
    batch: ScheduleBatch,
) -> bool:
    """Whether this extend batch runs Arm C's fused prompt + sibling-branch forward."""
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
    *,
    prune_before_lm_head: bool,
    order: str,
) -> None:
    """Append R sibling first-code tokens per request onto a freshly prepared
    ScheduleBatch so a single decoder forward computes prompt + sibling branches
    without writing branches into RadixCache or changing req.origin_input_ids.
    """
    from sglang.srt.mem_cache.allocation import alloc_token_slots

    root_codes, root_tokens_cpu = ordered_roots(trie_constraint, order)
    num_branches = len(root_codes)
    bs = len(batch.reqs)
    prompt_extend_lens = list(batch.extend_lens)
    prompt_seq_lens = batch.seq_lens_cpu.tolist()
    prefix_lens = list(batch.prefix_lens)
    prompt_num_tokens = int(batch.extend_num_tokens)
    branch_num_tokens = bs * num_branches
    total_num_tokens = prompt_num_tokens + branch_num_tokens

    assert sum(prompt_extend_lens) == prompt_num_tokens
    assert all(
        p == prefix + ext and ext > 0
        for p, prefix, ext in zip(
            prompt_seq_lens, prefix_lens, prompt_extend_lens, strict=True
        )
    )
    assert batch.prefill_input_ids_cpu is not None or batch.input_ids is not None

    entries: List[FusedPrefillRequestEntry] = []
    p_cursor = 0
    b_cursor = prompt_num_tokens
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
                output_start=projected_output_rows,
            )
        )
        prompt_last = p_cursor + ext_len - 1
        projected_output_rows += 1 + kept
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
            torch.full((num_branches,), p_len, dtype=torch.int64, device=batch.device)
        )

    device = batch.device
    req_to_token = batch.req_to_token_pool.req_to_token
    max_p_len = max(prompt_seq_lens)
    prompt_page_table = req_to_token[batch.req_pool_indices, :max_p_len].to(torch.int32)
    prompt_cache_seqlens = async_h2d(prompt_seq_lens, dtype=torch.int32, device=device)
    prompt_cu_q = async_h2d(
        list(accumulate(prompt_extend_lens, initial=0)),
        dtype=torch.int32,
        device=device,
    )
    prompt_cu_k = async_h2d(
        list(accumulate(prompt_seq_lens, initial=0)),
        dtype=torch.int32,
        device=device,
    )

    context_parts = [
        prompt_page_table[i, :length] for i, length in enumerate(prompt_seq_lens)
    ]
    branch_row_indices = torch.arange(
        branch_num_tokens, dtype=torch.int32, device=device
    ).view(bs, num_branches)
    if batch.prefill_input_ids_cpu is not None:
        combined = torch.cat([batch.prefill_input_ids_cpu, root_tokens_cpu.repeat(bs)])
        if is_pin_memory_available(device):
            combined = combined.pin_memory()
    else:
        combined = torch.cat(
            [
                batch.input_ids,
                (root_codes + trie_constraint.config.token_start).repeat(bs),
            ]
        )

    # Hand off private slots to the group at relay, including every orphan.
    branch_cache_loc = alloc_token_slots(batch.tree_cache, branch_num_tokens)
    branch_decode_slots = branch_cache_loc.to(torch.int32).view(bs, num_branches)
    branch_decode_lens = torch.ones(bs, dtype=torch.int32, device=device)
    plan = FusedPrefillPlan(
        entries=entries,
        prompt_num_tokens=prompt_num_tokens,
        branch_num_tokens=branch_num_tokens,
        total_num_tokens=total_num_tokens,
        root_codes=root_codes,
        config=trie_constraint.config,
        positions=torch.cat(positions_parts),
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
        branch_context_cu_seqlens=prompt_cu_k,
        branch_decode_slots=branch_decode_slots,
        branch_decode_lens=branch_decode_lens,
        prune_before_lm_head=prune_before_lm_head,
        projected_output_rows=projected_output_rows,
    )
    batch.qrp_fused_prefill_plan = plan
    if batch.prefill_input_ids_cpu is not None:
        batch.prefill_input_ids_cpu = combined
    else:
        batch.input_ids = combined
    batch.out_cache_loc = torch.cat([batch.out_cache_loc, branch_cache_loc])
    batch.extend_num_tokens = total_num_tokens
