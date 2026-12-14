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

"""Shared-prefix beam attention kernels against an FP32 reference."""

import itertools
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.beam_shared_context import shared_context_attention
from sglang.kernels.ops.attention.beam_shared_context_split_kv import (
    partial_buffers,
    shared_context_attention_split_kv,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

KERNELS = {
    "default": shared_context_attention,
    "split_kv": shared_context_attention_split_kv,
}
# Rows no kernel call may write: each bucket owns only its row_indices.
SENTINEL = 7.0


def _bucket(context_lens, decode_lens, *, beam_width, rows, slots, decode_capacity):
    """One width bucket at scattered K/V slots; decode capacity exceeds the decode lengths."""
    device = rows.device
    num_context = sum(context_lens)
    context_slots = slots[:num_context]
    decode_slots = slots[
        num_context : num_context + len(context_lens) * decode_capacity * beam_width
    ].view(len(context_lens), decode_capacity * beam_width)
    return SimpleNamespace(
        row_indices=rows.to(torch.int32),
        context_slots=context_slots,
        context_cu_seqlens=torch.tensor(
            [0, *itertools.accumulate(context_lens)], dtype=torch.int32, device=device
        ),
        decode_slots=decode_slots,
        decode_lens=torch.tensor(decode_lens, dtype=torch.int32, device=device),
        beam_width=beam_width,
    )


def _reference(q, k_buffer, v_buffer, bucket, softmax_scale, output):
    q_per_kv = q.shape[1] // k_buffer.shape[1]
    bounds = itertools.pairwise(bucket.context_cu_seqlens.tolist())
    for group, (start, end) in enumerate(bounds):
        rows = bucket.row_indices[group].long()
        decode_len = int(bucket.decode_lens[group])
        context = bucket.context_slots[start:end].long()
        decode = (
            bucket.decode_slots[group].view(-1, bucket.beam_width)[:decode_len].T.long()
        )
        query = q[rows].float()
        k_context = k_buffer[context].repeat_interleave(q_per_kv, dim=1).float()
        v_context = v_buffer[context].repeat_interleave(q_per_kv, dim=1).float()
        k_decode = k_buffer[decode].repeat_interleave(q_per_kv, dim=2).float()
        v_decode = v_buffer[decode].repeat_interleave(q_per_kv, dim=2).float()
        scores = torch.cat(
            (
                torch.einsum("bhd,lhd->bhl", query, k_context),
                torch.einsum("bhd,bthd->bht", query, k_decode),
            ),
            dim=-1,
        )
        probabilities = (scores * softmax_scale).softmax(dim=-1)
        num_context = context.numel()
        output[rows] = torch.einsum(
            "bhl,lhd->bhd", probabilities[..., :num_context], v_context
        ) + torch.einsum("bht,bthd->bhd", probabilities[..., num_context:], v_decode)


def _case(
    groups_per_width,
    *,
    q_heads=4,
    kv_heads=2,
    head_dim=64,
    decode_capacity=3,
    num_slots=1 << 14,
    unowned_rows=0,
):
    """Width buckets at shuffled rows of one Q, and their reference.

    `unowned_rows` rows of Q belong to no bucket and keep SENTINEL.
    """
    torch.manual_seed(0)
    device = torch.device("cuda")
    owned_rows = sum(w * len(c) for w, (c, _) in groups_per_width.items())
    num_rows = owned_rows + unowned_rows
    rows = torch.randperm(num_rows, device=device)[:owned_rows]
    slots = torch.randperm(num_slots, device=device).to(torch.int32)
    q = torch.randn(num_rows, q_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_buffer = torch.randn(
        num_slots, kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    v_buffer = torch.randn_like(k_buffer)
    softmax_scale = 1.0 / math.sqrt(head_dim)
    buckets = []
    reference = torch.full(q.shape, SENTINEL, dtype=torch.float32, device=device)
    for beam_width, (context_lens, decode_lens) in groups_per_width.items():
        bucket_rows = beam_width * len(context_lens)
        width_rows, rows = rows.split((bucket_rows, rows.numel() - bucket_rows))
        bucket_slots = (
            sum(context_lens) + len(context_lens) * decode_capacity * beam_width
        )
        bucket_slot_ids, slots = slots.split(
            (bucket_slots, slots.numel() - bucket_slots)
        )
        bucket = _bucket(
            context_lens,
            decode_lens,
            beam_width=beam_width,
            rows=width_rows.view(len(context_lens), beam_width),
            slots=bucket_slot_ids,
            decode_capacity=decode_capacity,
        )
        _reference(q, k_buffer, v_buffer, bucket, softmax_scale, reference)
        buckets.append(bucket)
    return SimpleNamespace(
        q=q,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        buckets=buckets,
        softmax_scale=softmax_scale,
        reference=reference,
    )


def _run(kernel, case, *, poison_partials=False, **kwargs):
    output = torch.full_like(case.q, SENTINEL)
    for bucket in case.buckets:
        if poison_partials:
            for buffer in partial_buffers(case.q.device, 1, 1):
                buffer.fill_(float("nan"))
        kernel(
            case.q,
            case.k_buffer,
            case.v_buffer,
            bucket.row_indices,
            bucket.context_slots,
            bucket.context_cu_seqlens,
            bucket.decode_slots,
            bucket.decode_lens,
            output=output,
            softmax_scale=case.softmax_scale,
            **kwargs,
        )
    return output


def _fused_prefill_batch(table, slots):
    from sglang.srt.beam_search.first_level_opt import (
        augment_schedule_batch_for_fused_prefill,
        ordered_roots,
    )
    from sglang.srt.beam_search.forward_inputs import build_beam_forward_inputs
    from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
    from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
    from sglang.srt.model_executor.forward_mode import ForwardMode

    device = table.device
    trie = BeamTrieConstraint(
        TrieOutputHeadConfig("", 10, 3, 3),
        torch.ones(3, device=device, dtype=torch.bool),
        torch.ones((3, 3), device=device, dtype=torch.bool),
        torch.ones((9, 3), device=device, dtype=torch.bool),
        None,
        (3, 9, 27),
    )
    ordered_roots(trie, "reverse")
    rows = torch.tensor([3, 1], device=device)
    req_to_token = table.new_zeros((4, 8))
    req_to_token[rows] = table
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(beam_group=SimpleNamespace(beam_width=w)) for w in (2, 4)
        ],
        device=device,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        req_pool_indices=rows,
        tree_cache=None,
        seq_lens_cpu=torch.tensor([4, 8]),
        extend_lens=[4, 3],
        prefix_lens=[0, 5],
        extend_num_tokens=7,
        input_ids=torch.arange(7, device=device),
        prefill_input_ids_cpu=None,
        out_cache_loc=torch.cat([table[0, :4], table[1, 5:]]),
    )
    with patch("sglang.srt.mem_cache.allocation.alloc_token_slots", return_value=slots):
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            augment_schedule_batch_for_fused_prefill(
                batch, trie, order="reverse", prune_before_lm_head=True
            )
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    return SimpleNamespace(
        batch_size=2,
        forward_mode=ForwardMode.EXTEND,
        beam=build_beam_forward_inputs(
            batch, SimpleNamespace(beam_trie_compact_enabled=True)
        ),
    )


class TestBeamSharedContextAttention(CustomTestCase):
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
        "FA4 requires SM90 or newer",
    )
    def test_fused_prefill_sibling_isolation(self):
        """Each sibling sees exactly its own K/V and the complete prompt,
        including a cached prefix. Changing one sibling cannot affect others.
        """
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
            FlashAttentionMetadata,
        )
        from sglang.srt.layers.radix_attention import RadixAttention

        capability = torch.cuda.get_device_capability()
        if capability[0] == 12:
            from sglang.kernels.ops.attention.flash_attention_v4_sm120 import (
                flash_attn_with_kvcache,
            )
        else:
            from sglang.kernels.ops.attention.flash_attention_v4 import (
                flash_attn_with_kvcache,
            )

        fa = FlashAttentionBackend.__new__(FlashAttentionBackend)
        fa.fa_impl_ver = 4
        fa._fa_kernels = {4: (None, flash_attn_with_kvcache)}
        fa.device_capability = capability
        fa.forward_metadata = FlashAttentionMetadata()
        fa.page_size = fa.num_splits = fa.decode_num_splits = 1
        fa.use_mla = fa.fa_skip_kv_cache = False
        fa.kv_cache_dtype_str = "auto"
        fa.kv_cache_is_mxfp8 = fa.mxfp8_via_bf16 = False
        fa.local_attn_builder = None
        layer = RadixAttention(4, 128, 128**-0.5, 2, layer_id=0)
        # Four uncached tokens in the first prompt and the last three of eight
        # in the second. The six sibling queries follow both prompts.
        for name, kernel in KERNELS.items():
            with self.subTest(kernel=name):
                case = _case({3: ([4, 8], [1, 1])}, head_dim=128, decode_capacity=1)
                bucket = case.buckets[0]
                kv = SimpleNamespace(kv=lambda: (case.k_buffer, case.v_buffer))
                fa.token_to_kv_pool = SimpleNamespace(
                    layer_router=SimpleNamespace(read=lambda layer_id: kv)
                )
                fa._fused_prefill_branch_kernel = kernel
                prompt = torch.randn_like(case.q[:1].expand(7, -1, -1))
                rows = bucket.row_indices.flatten().long()
                q = torch.cat([prompt, case.q[rows]])
                table = torch.zeros(2, 8, dtype=torch.int32, device="cuda")
                table[0, :4] = bucket.context_slots[:4]
                table[1] = bucket.context_slots[4:]
                batch = _fused_prefill_batch(table, bucket.decode_slots.flatten())

                def forward():
                    return fa.forward_extend(q, None, None, layer, batch).view_as(q)

                output = forward()
                for i, end in enumerate((1, 2, 3, 4, 6, 7, 8)):
                    slots = table[int(i >= 4), :end]
                    keys = case.k_buffer[slots].float().repeat_interleave(2, dim=1)
                    values = case.v_buffer[slots].float().repeat_interleave(2, dim=1)
                    scores = torch.einsum("hd,lhd->hl", q[i].float(), keys)
                    ref = torch.einsum(
                        "hl,lhd->hd", (scores * layer.scaling).softmax(-1), values
                    )
                    torch.testing.assert_close(
                        output[i].float(), ref, rtol=1e-2, atol=1e-2
                    )
                torch.testing.assert_close(
                    output[7:].float(), case.reference[rows], rtol=1e-2, atol=1e-2
                )
                row = 7 + 3
                slot = int(bucket.decode_slots[1, 0])
                case.k_buffer[slot] = q[row, ::2] * 8
                case.v_buffer[slot].fill_(8)
                changed = forward()
                self.assertGreater((changed[row] - output[row]).abs().max().item(), 1)
                other = torch.arange(len(q), device="cuda") != row
                torch.testing.assert_close(
                    changed[other], output[other], atol=0, rtol=0
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_kernels_match_fp32_reference(self):
        """Each kernel writes only its buckets' rows. Split-KV also with empty
        splits, and with its kept partials poisoned: a launch must write every
        partial it reads."""
        case = _case(
            {
                256: ([700, 2048], [3, 1]),
                8: ([65, 1, 129], [1, 2, 3]),
                3: ([40], [2]),
            },
            q_heads=16,
            kv_heads=8,
            head_dim=128,
            unowned_rows=5,
        )
        variants = [("default", shared_context_attention, {})] + [
            (f"split_kv/{n}", shared_context_attention_split_kv, {"num_splits": n})
            for n in (None, 1, 8)
        ]
        for name, kernel, kwargs in variants:
            with self.subTest(kernel=name):
                # The first run sizes the kept partials that the second poisons.
                _run(kernel, case, **kwargs)
                output = _run(kernel, case, poison_partials=True, **kwargs)
                torch.testing.assert_close(
                    output.float(), case.reference, rtol=1e-2, atol=1e-2
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_kv_cache_past_2_31_elements(self):
        """KV offsets past 2^31 elements must not wrap (illegal memory access)."""
        if torch.cuda.mem_get_info()[0] < 6 << 30:
            self.skipTest("needs 6 GB of free GPU memory")
        device = torch.device("cuda")
        heads, kv_heads, head_dim, width, capacity = 4, 2, 64, 16, 3
        context_lens, decode_lens = [70, 300], [2, 1]
        first_slot = (1 << 31) // (kv_heads * head_dim) + 16
        num_used = sum(context_lens) + len(context_lens) * capacity * width
        torch.manual_seed(0)
        # One tensor serves as both K and V.
        kv = torch.empty(
            first_slot + num_used,
            kv_heads,
            head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        kv[first_slot:] = torch.randn(
            num_used, kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        rows = torch.randperm(len(context_lens) * width, device=device)
        bucket = _bucket(
            context_lens,
            decode_lens,
            beam_width=width,
            rows=rows.view(len(context_lens), width),
            slots=torch.arange(
                first_slot, first_slot + num_used, dtype=torch.int32, device=device
            ),
            decode_capacity=capacity,
        )
        q = torch.randn(
            rows.numel(), heads, head_dim, dtype=torch.bfloat16, device=device
        )
        scale = 1.0 / math.sqrt(head_dim)
        reference = torch.empty(q.shape, dtype=torch.float32, device=device)
        _reference(q, kv, kv, bucket, scale, reference)
        for name, kernel in KERNELS.items():
            with self.subTest(kernel=name):
                output = kernel(
                    q,
                    kv,
                    kv,
                    bucket.row_indices,
                    bucket.context_slots,
                    bucket.context_cu_seqlens,
                    bucket.decode_slots,
                    bucket.decode_lens,
                    softmax_scale=scale,
                )
                torch.testing.assert_close(
                    output.float(), reference, rtol=1e-2, atol=1e-2
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_graph_replay_refreshes_mixed_depths_and_row_mapping(self):
        torch.manual_seed(17)
        width, max_context, max_decode = 8, 80, 3
        with torch.device("cuda"):
            q = torch.randn((16, 4, 64), dtype=torch.bfloat16)
            k = torch.randn((256, 2, 64), dtype=torch.bfloat16)
            v = torch.randn_like(k)
            rows = torch.arange(16, dtype=torch.int32).view(2, width)
            slots = torch.arange(160, 208, dtype=torch.int32).view(2, 24)
            a = (
                rows,
                torch.arange(150, dtype=torch.int32),
                torch.tensor([0, 5, 150], dtype=torch.int32),
                slots[:, :16],
                torch.tensor([1, 2], dtype=torch.int32),
            )
            b = (
                rows.flip((0, 1)),
                torch.tensor([5, 4, 3], dtype=torch.int32),
                torch.tensor([0, 2, 3], dtype=torch.int32),
                slots.flip((1,)),
                torch.tensor([3, 1], dtype=torch.int32),
            )
            staged = (
                torch.empty_like(rows),
                torch.empty(2 * max_context, dtype=torch.int32),
                torch.empty(3, dtype=torch.int32),
                torch.empty((2, width * max_decode), dtype=torch.int32),
                torch.empty(2, dtype=torch.int32),
            )

        def stage(source):
            row_indices, context_slots, cu_seqlens, decode_slots, decode_lens = source
            staged[1].fill_(255)
            staged[3].fill_(255)
            staged[0].copy_(row_indices)
            staged[1][: context_slots.numel()].copy_(context_slots)
            staged[2].copy_(cu_seqlens)
            staged[3][:, : decode_slots.shape[1]].copy_(decode_slots)
            staged[4].copy_(decode_lens)

        for name, kernel in KERNELS.items():
            with self.subTest(kernel=name):
                stage(a)
                kernel(q, k, v, *staged, softmax_scale=0.125)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = kernel(q, k, v, *staged, softmax_scale=0.125)
                for source in (a, b, a):
                    stage(source)
                    graph.replay()
                    expected = shared_context_attention(
                        q, k, v, *source, softmax_scale=0.125
                    )
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        output.float(), expected.float(), rtol=1e-2, atol=1e-2
                    )


if __name__ == "__main__":
    unittest.main()
