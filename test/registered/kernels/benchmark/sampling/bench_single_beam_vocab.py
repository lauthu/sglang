# SPDX-License-Identifier: Apache-2.0
"""SM120 eager vocabulary projection through selection, including KV remap."""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.vocab_head_projection import fused_vocab_head_project
from sglang.kernels.ops.sampling._single_beam_vocab import try_select_single_vocab
from sglang.kernels.ops.sampling.mega_vocab_select import cutedsl_select_vocab_beams
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


@marker.parametrize(
    "groups,eos", [(b, eos) for b in (1, 2, 4, 8) for eos in (False, True)]
)
@marker.benchmark("impl", ["staged", "single"], gate=["single"])
def benchmark(groups: int, eos: bool, impl: str):
    if not current_arch().is_sm(12, 0):
        marker.skip("Cooperative decode requires SM120")
    # Eager timing keeps staged descriptor uploads valid and flushes L2
    # before each K1. Include K1 so selection reads freshly written logits.
    w, vocab, hidden = 256, 151936, 1024
    count = groups * w
    gen = torch.Generator(device="cuda").manual_seed(1218)
    x = torch.randn((count, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
    weight = (
        torch.randn((vocab, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    cum = -torch.rand(count, device="cuda", generator=gen)
    stop = torch.tensor([151645] if eos else [], device="cuda", dtype=torch.int64)
    kv = torch.arange(count * 1024, device="cuda", dtype=torch.int32).view(count, 1024)
    rows = torch.arange(count, device="cuda")
    if impl == "single" and groups > 1:
        cum = tuple(part.clone() for part in cum.split(w))
        rows = tuple(part.clone() for part in rows.split(w))

    def run(x, weight, cum, stop, kv, rows):
        logits, stats = fused_vocab_head_project(
            x, weight, vocab_size=vocab, defer_merge=impl == "single"
        )
        common = {
            "leader_logits": logits[:groups],
            "tail_logits": logits[groups:],
            "leader_rows": list(range(groups)),
            "tail_starts": [g * (w - 1) for g in range(groups)],
            "beam_widths": [w] * groups,
            "cum_logprobs": cum,
            "stop_token_ids": [stop] * groups,
            "req_to_token": kv,
            "kv_rows": rows,
            "kv_starts": [128] * groups,
            "kv_len": 2,
        }
        if impl == "single":
            selected = try_select_single_vocab(
                **common,
                leader_tile_stats=stats[:groups],
                tail_tile_stats=stats[groups:],
            )
            if selected is None:
                marker.skip("No matching cooperative vocabulary selector")
        else:
            selected = cutedsl_select_vocab_beams(
                **common,
                leader_normalizer=stats[:groups],
                tail_normalizer=stats[groups:],
            )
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
