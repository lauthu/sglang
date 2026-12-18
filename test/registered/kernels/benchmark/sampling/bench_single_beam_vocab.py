# SPDX-License-Identifier: Apache-2.0
"""Vocabulary projection through prefill or decode selection, including KV remap."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.vocab_head_projection import fused_vocab_head_project
from sglang.kernels.ops.sampling._single_beam import supported_arch
from sglang.kernels.ops.sampling._single_beam_vocab import try_select_single_vocab
from sglang.kernels.ops.sampling.mega_vocab_select import cutedsl_select_vocab_beams
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


@marker.parametrize(
    "phase,groups,eos,vocab",
    [("decode", b, eos, 151936) for b in (1, 2, 4, 8) for eos in (False, True)]
    + [("decode", 1, True, 32000), ("decode", 2, False, 128008)]
    + [("prefill", b, True, 151936) for b in (1, 8)],
)
@marker.benchmark("impl", ["staged", "single"], gate=["single"])
def benchmark(phase: str, groups: int, eos: bool, vocab: int, impl: str):
    if not supported_arch():
        marker.skip("Cooperative selection requires SM90, SM100 or SM120")
    # Eager timing keeps staged descriptor uploads valid and flushes L2
    # before each K1. Include K1 so selection reads freshly written logits.
    w, hidden = 256, 1024
    first_step = phase != "decode"
    parents = 1 if first_step else w
    count = groups * parents
    gen = torch.Generator(device="cuda").manual_seed(1218)
    x = torch.randn((count, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
    weight = (
        torch.randn((vocab, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    cum = -torch.rand(count, device="cuda", generator=gen)
    stop = torch.tensor([vocab - 291] if eos else [], device="cuda", dtype=torch.int64)
    kv = torch.arange(count * 1024, device="cuda", dtype=torch.int32).view(count, 1024)
    rows = torch.arange(count, device="cuda")
    if impl == "single" and groups > 1:
        cum = tuple(part.clone() for part in cum.split(parents))
        rows = tuple(part.clone() for part in rows.split(parents))

    def run(x, weight, cum, stop, kv, rows):
        if first_step:
            logits = torch.nn.functional.linear(x, weight).float()
        else:
            logits, stats = fused_vocab_head_project(
                x, weight, vocab_size=vocab, defer_merge=impl == "single"
            )
        common = {
            "leader_logits": logits[:groups],
            "leader_rows": list(range(groups)),
            "first_step": first_step,
            "beam_widths": [w] * groups,
            "cum_logprobs": cum,
            "stop_token_ids": [stop] * groups,
        }
        if not first_step:
            common.update(
                tail_logits=logits[groups:],
                tail_starts=[g * (w - 1) for g in range(groups)],
                req_to_token=kv,
                kv_rows=rows,
                kv_starts=[128] * groups,
                kv_len=2,
            )
            if impl == "single":
                common.update(
                    leader_tile_stats=stats[:groups], tail_tile_stats=stats[groups:]
                )
            else:
                common.update(
                    leader_normalizer=stats[:groups], tail_normalizer=stats[groups:]
                )
        if impl == "single":
            selected = try_select_single_vocab(**common)
            if selected is None:
                marker.skip("No matching cooperative vocabulary selector")
        else:
            selected = cutedsl_select_vocab_beams(**common)
        return selected.tokens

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
