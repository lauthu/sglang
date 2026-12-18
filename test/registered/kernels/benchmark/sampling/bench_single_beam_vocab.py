# SPDX-License-Identifier: Apache-2.0
"""Eager vocabulary LM head through selection, including EOS and decode KV remap.

BF16 decode models shared-context attention. At V=151936 the SM120 Mega
path uses the tiled LM head. Other shapes and FP32 decode use native logits.
"""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.vocab_head_projection import (
    fused_vocab_head_project,
    fused_vocab_head_projection_supported,
)
from sglang.kernels.ops.sampling._single_beam import supported_arch
from sglang.kernels.ops.sampling._single_beam_vocab import (
    prepare_native_decode,
    prepare_tiled_decode,
    prepare_vocab_prefill,
    try_select_single_vocab,
)
from sglang.srt.beam_search.fork import remap_kv_mapping
from sglang.srt.beam_search.joint_select import joint_select
from sglang.srt.layers.logsumexp import row_logsumexp
from sglang.srt.layers.vocab_parallel_embedding import pad_vocab_size
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


@marker.parametrize(
    "phase,groups,eos,vocab",
    [("decode_bf16", b, eos, 151936) for b in (1, 2, 4, 8) for eos in (False, True)]
    + [("decode_bf16", b, True, 32008) for b in (1, 8)]
    + [("decode_bf16", 1, True, 32000), ("decode_bf16", 2, False, 128008)]
    + [
        (phase, b, True, 151936) for phase in ("prefill", "decode_fp32") for b in (1, 8)
    ],
    ci_vals=[
        ("decode_bf16", 1, True, 151936),
        ("decode_bf16", 2, False, 151936),
        ("decode_bf16", 1, True, 32008),
        ("decode_fp32", 1, True, 151936),
        ("prefill", 1, True, 151936),
    ],
)
@marker.benchmark("impl", ["default", "single"], gate=["single"])
def benchmark(phase: str, groups: int, eos: bool, vocab: int, impl: str):
    if not torch.cuda.is_available() or not supported_arch():
        marker.skip("Cooperative selection requires SM90, SM100 or SM120")
    from sglang.srt.beam_search.coordinator import _rows_topk_logprobs

    width, hidden = 256, 1024
    first_step = phase == "prefill"
    parents = 1 if first_step else width
    count = groups * parents
    dtype = torch.bfloat16 if phase == "decode_bf16" else torch.float32
    gen = torch.Generator(device="cuda").manual_seed(1218)
    x = torch.randn((count, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
    weight = (
        torch.randn(
            (pad_vocab_size(vocab), hidden), device="cuda", dtype=x.dtype, generator=gen
        )
        * 0.02
    )
    # Make the stop token a real winner for the first leader.
    if eos:
        weight[vocab - 291] = x[0] * 0.01
    stop = torch.tensor([vocab - 291] if eos else [], device="cuda", dtype=torch.int64)
    cum = tuple(
        torch.zeros(1, device="cuda")
        if first_step
        else -torch.rand(width, device="cuda", generator=gen)
        for _ in range(groups)
    )
    rows = tuple(
        torch.arange(i * width, (i + 1) * width, device="cuda") for i in range(groups)
    )
    kv = torch.arange(count * 1024, device="cuda", dtype=torch.int32).view(count, 1024)
    prefix, kv_len = 128, 2
    single = impl == "single"
    tiled = (
        single
        and dtype == torch.bfloat16
        and current_arch().is_sm(12, 0)
        and vocab == 151936
    )
    if single:
        if first_step:
            ready = prepare_vocab_prefill(x.device, dtype)
        elif tiled:
            ready = fused_vocab_head_projection_supported(
                x, weight, vocab
            ) and prepare_tiled_decode(x.device, vocab)
        else:
            ready = prepare_native_decode(x.device, dtype, vocab, row_logsumexp)
        if not ready:
            marker.skip(f"Unsupported or uncalibrated {phase} selector for V={vocab}")

    def run(x, weight, cum, stop, kv, rows):
        stats = None
        if tiled:
            logits, stats = fused_vocab_head_project(
                x, weight, vocab_size=vocab, defer_merge=True
            )
        else:
            # Keep the physical row stride of the padded BF16 LM head.
            logits = torch.nn.functional.linear(x, weight)[:, :vocab].to(dtype)

        if not single:
            results = []
            for i in range(groups):
                pieces = [logits[i : i + 1]]
                if not first_step:
                    start = groups + i * (width - 1)
                    pieces.append(logits[start : start + width - 1])
                lp, tokens = _rows_topk_logprobs(
                    pieces, 2 * width, use_row_logsumexp_kernel=True
                )
                selected = joint_select(cum[i], lp, tokens, stop, width)
                if not first_step:
                    remap_kv_mapping(
                        kv, rows[i], selected.parent_idx, prefix, prefix + kv_len
                    )
                results.append(selected.next_tokens)
            return results

        selected = try_select_single_vocab(
            leader_logits=logits[:groups],
            leader_rows=list(range(groups)),
            first_step=first_step,
            beam_widths=[width] * groups,
            cum_logprobs=cum,
            stop_token_ids=[stop] * groups,
            native_decode=not first_step and not tiled,
            tail_logits=None if first_step else logits[groups:],
            tail_starts=None
            if first_step
            else [i * (width - 1) for i in range(groups)],
            leader_tile_stats=None if stats is None else stats[:groups],
            tail_tile_stats=None if stats is None else stats[groups:],
            req_to_token=None if first_step else kv,
            kv_rows=None if first_step else rows,
            kv_starts=None if first_step else [prefix] * groups,
            kv_len=0 if first_step else kv_len,
        )
        if selected is None:
            marker.skip(
                f"No cooperative {phase} selector for V={vocab}, stride={logits.stride(0)}"
            )
        return selected.tokens

    # The default vocabulary path runs per-request tensor operations eagerly.
    # Flush L2 before each LM head so both selectors read freshly written logits.
    return marker.do_bench(
        run,
        input_args=(x, weight, cum, stop, kv, rows),
        use_cuda_graph=False,
        estimated_time_ms=None,
        replay_iters=100,
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
