# SPDX-License-Identifier: Apache-2.0
"""SM120 projection through trie selection, including D1 KV remap."""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.trie_head_projection import fused_trie_head_project
from sglang.kernels.ops.sampling._single_beam_trie import (
    build_single_trie_metadata,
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
    degree = 248 if c == 256 and depth == 1 else 16
    mask[:, :degree] = True
    return prefix, mask, None


@marker.parametrize("groups", [1, 2, 4, 8], ci_vals=[1, 2])
@marker.parametrize("depth,c", [(1, 8192), (2, 8192), (1, 256), (2, 256)])
@marker.benchmark("impl", ["staged", "single"], gate=["single"])
def benchmark(depth: int, c: int, groups: int, impl: str):
    if not current_arch().is_sm(12, 0):
        marker.skip("Cooperative decode requires SM120")
    # Both LM heads exceed L2, including for the smaller hidden dimension.
    # The static catalog, compact index and descriptors persist across steps.
    width, hidden = (2000, 2048) if c == 8192 else (1800, 1024)
    w = width * groups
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
    if not final:
        cum.view(groups, width)[:, c:] = -torch.inf
    rows = torch.arange(w, device="cuda")
    kv = torch.arange(w * 1024, device="cuda", dtype=torch.int32).view(w, 1024)
    single = impl == "single"
    if single:
        meta = build_single_trie_metadata(
            codebook_size=c, child_masks=mask, sparse_csr=csr
        )
    else:
        workspace = TrieWorkspacePool(x.device, static_descriptors=True)

    def run(x, weight, depths, prefix, cum, kv, rows):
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
            "tail_logits": logits[groups:],
            "leader_rows": list(range(groups)),
            "tail_starts": [i * (width - 1) for i in range(groups)],
            "beam_widths": [width] * groups,
            "cum_logprobs": cum,
            "prefix_codes": prefix,
            "depth": depth,
            "final": final,
            "codebook_size": c,
            "token_start": start + depth * c,
            "child_masks": mask,
            "sparse_csr": csr,
            "req_to_token": None if final else kv,
            "kv_rows": None if final else rows,
            "kv_starts": None if final else [128] * groups,
            "kv_len": 0 if final else 1,
        }
        if single:
            selected = try_select_single_trie(
                **common,
                metadata=meta,
                leader_tile_stats=stats[:groups],
                tail_tile_stats=stats[groups:],
            )
            if selected is None:
                marker.skip("No matching cooperative trie selector")
        else:
            selected = cutedsl_select_trie_beams(
                **common,
                workspace=workspace,
                leader_normalizer=stats[:groups],
                tail_normalizer=stats[groups:],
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
