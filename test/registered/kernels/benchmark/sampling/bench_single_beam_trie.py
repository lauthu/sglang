# SPDX-License-Identifier: Apache-2.0
"""Projection through trie selection, including D1 KV remap."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.trie_head_projection import fused_trie_head_project
from sglang.kernels.ops.sampling._single_beam import supported_arch
from sglang.kernels.ops.sampling._single_beam_trie import (
    build_single_trie_metadata,
    prepare_trie_prefill,
    try_select_single_trie,
)
from sglang.kernels.ops.sampling.mega_beam_select import (
    TrieWorkspacePool,
    cutedsl_select_trie_beams,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


def _catalog(w, c, depth, gen):
    if c == 8192 and depth == 2:
        # Most prefixes have only two children. One long row fixes the
        # original CSR stride at 2048 even when the frontier misses it.
        count, degree = 144069, 1393
        keys = torch.arange(count, device="cuda", dtype=torch.int32) * 457
        offsets = (
            torch.arange(count + 1, device="cuda", dtype=torch.int32) * 2 + degree - 2
        )
        offsets[0] = 0
        values = torch.cat(
            (
                torch.arange(degree, device="cuda", dtype=torch.int16),
                torch.tensor([25, 1701], device="cuda", dtype=torch.int16).repeat(
                    count - 1
                ),
            )
        )
        ab = keys[torch.randint(1, count, (w,), device="cuda", generator=gen)].long()
        return (
            torch.stack((ab // c, ab % c), dim=1),
            None,
            (keys, offsets, values, degree),
        )

    prefix = torch.randint(c, (w, depth), device="cuda", generator=gen)
    mask = torch.zeros((c**depth, c), device="cuda", dtype=torch.bool)
    # The small codebook is nearly full at D1, much sparser at D2.
    degree = c if depth == 0 else (248 if c == 256 and depth == 1 else 16)
    mask[:, :degree] = True
    return prefix, mask, None


@marker.parametrize("groups", [1, 2, 4, 8], ci_vals=[1, 2])
@marker.parametrize(
    "depth,c", [(0, 8192), (1, 8192), (2, 8192), (0, 256), (1, 256), (2, 256)]
)
@marker.benchmark("impl", ["staged", "single"], gate=["single"])
def benchmark(depth: int, c: int, groups: int, impl: str):
    if not torch.cuda.is_available() or not supported_arch():
        marker.skip("Cooperative beam selection requires SM90, SM100 or SM120")
    # Both LM heads exceed L2, including for the smaller hidden dimension.
    # The static catalog, compact index and descriptors persist across steps.
    width, hidden = (2000, 2048) if c == 8192 else (1800, 1024)
    w = groups if depth == 0 else width * groups
    final = depth == 2
    gen = torch.Generator(device="cuda").manual_seed(1218)
    prefix, mask, csr = _catalog(w, c, depth, gen)
    vocab, start = 151936, 32000
    x = torch.randn((w, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
    weight = (
        torch.randn((vocab, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.02
    )
    depths = torch.full((w,), depth, device="cuda", dtype=torch.int64)
    cum = -torch.rand(w, device="cuda", generator=gen)
    if depth == 1:
        cum.view(groups, width)[:, c:] = -torch.inf
    rows = torch.arange(w, device="cuda")
    kv = torch.arange(w * 1024, device="cuda", dtype=torch.int32).view(w, 1024)
    single = impl == "single"
    if single:
        if depth == 0 and not prepare_trie_prefill(x.device, vocab):
            marker.skip("D0 reduction did not match torch.logsumexp")
        meta = build_single_trie_metadata(
            codebook_size=c, child_masks=mask, sparse_csr=csr
        )
    else:
        workspace = TrieWorkspacePool(x.device, static_descriptors=True)

    def run(x, weight, depths, prefix, cum, kv, rows):
        if depth == 0:
            logits = torch.nn.functional.linear(x, weight).float()
            stats = None
            if not single:
                # The staged reference uses a separate [1,V] reduction per request.
                lse = [torch.logsumexp(row, dim=-1) for row in logits.split(1)]
                stats = torch.nn.functional.pad(torch.cat(lse)[:, None], (1, 0))
                logits = logits[:, start : start + c]
        else:
            logits, stats = fused_trie_head_project(
                x,
                weight,
                depths,
                vocab_size=vocab,
                token_start=start,
                codebook_size=c,
                defer_merge=single,
            )
        common = {
            "leader_logits": logits[:groups],
            "tail_logits": None if depth == 0 else logits[groups:],
            "leader_rows": list(range(groups)),
            "tail_starts": (
                None if depth == 0 else [i * (width - 1) for i in range(groups)]
            ),
            "beam_widths": [width] * groups,
            "cum_logprobs": cum,
            "prefix_codes": prefix,
            "depth": depth,
            "final": final,
            "codebook_size": c,
            "token_start": start + depth * c,
            "child_masks": mask,
            "sparse_csr": csr,
            "req_to_token": kv if depth == 1 else None,
            "kv_rows": rows if depth == 1 else None,
            "kv_starts": [128] * groups if depth == 1 else None,
            "kv_len": int(depth == 1),
        }
        if single:
            selected = try_select_single_trie(
                **common,
                metadata=meta,
                leader_tile_stats=None if depth == 0 else stats[:groups],
                tail_tile_stats=None if depth == 0 else stats[groups:],
            )
            if selected is None:
                marker.skip("No matching cooperative trie selector")
        else:
            selected = cutedsl_select_trie_beams(
                **common,
                workspace=workspace,
                leader_normalizer=stats[:groups],
                tail_normalizer=None if depth == 0 else stats[groups:],
            )
        return selected.tokens

    return marker.do_bench(
        run,
        input_args=(x, weight, depths, prefix, cum, kv, rows),
        replay_iters=100,
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
