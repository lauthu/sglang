# SPDX-License-Identifier: Apache-2.0
"""Graph replay from projection through trie selection, including D1 KV remap.

Both implementations capture one model batch. The default runs the original
selector per request, excluding serving-side graph input and output copies.
"""

from functools import partial
from types import SimpleNamespace

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.trie_head_projection import fused_trie_head_project
from sglang.kernels.ops.sampling._single_beam import supported_arch
from sglang.kernels.ops.sampling._single_beam_trie import (
    build_single_trie_metadata,
    prepare_trie_decode,
    prepare_trie_prefill,
    try_select_single_trie,
)
from sglang.kernels.ops.sampling._single_trie_norm import prepare_trie_norm
from sglang.srt.beam_search.fork import remap_kv_mapping
from sglang.srt.beam_search.joint_select import joint_select, select_final_topk
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint, _SparseLevel2
from sglang.srt.beam_search.trie_output_head import BeamTrieOutputHead, _project_lm_head
from sglang.srt.layers.logsumexp import row_logsumexp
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
@marker.benchmark("impl", ["default", "single"], gate=["single"])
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
        if depth and not prepare_trie_norm(x.device, vocab, row_logsumexp):
            marker.skip("Decode reduction did not match the original head")
        meta = build_single_trie_metadata(
            codebook_size=c, child_masks=mask, sparse_csr=csr
        )
        if meta is None or (
            depth
            and not prepare_trie_decode(
                x.device,
                final=final,
                sparse=csr is not None,
                max_degree=meta.max_degree,
                width=width,
                retain_logits=True,
            )
        ):
            marker.skip("No matching cooperative trie selector")
    else:
        # Only the measured level is materialized. Cardinalities are used
        # for request admission, outside the selection path.
        empty = torch.empty(0, dtype=torch.bool, device=x.device)
        trie = BeamTrieConstraint(
            config=TrieOutputHeadConfig(
                tensor_path="", token_start=start, codebook_size=c, num_codebooks=3
            ),
            root_mask=mask[0] if depth == 0 else empty,
            level1_masks=mask if depth == 1 else empty,
            level2_masks=mask if depth == 2 else None,
            level2_sparse=_SparseLevel2(*csr) if csr is not None else None,
            level_cardinalities=(0, 0, 0),
        )
        stops = torch.empty(0, dtype=torch.int64, device=x.device)
        head = BeamTrieOutputHead(trie.config, vocab)
        project = partial(_project_lm_head, SimpleNamespace(use_fp32_lm_head=False))

    def run(x, weight, depths, prefix, cum, kv, rows):
        if depth == 0:
            logits = torch.nn.functional.linear(x, weight).float()
            raw = None
        elif single:
            logits, raw = fused_trie_head_project(
                x,
                weight,
                depths,
                vocab_size=vocab,
                token_start=start,
                codebook_size=c,
                defer_merge=True,
                retain_logits=True,
            )
        else:
            out = head.project_mixed(
                x, weight, depths, project, lambda z: z, use_grouped_projection=True
            )
            logits, stats = out.logits.float(), out.normalizer
        if not single:
            # Projection stores all leaders first, then each request's tail.
            # Prefixes, scores and KV indices are already request-major.
            outputs = []
            nrows = width if depth else 1
            for i in range(groups):
                request = slice(i * nrows, (i + 1) * nrows)
                leader = slice(i, i + 1)
                pieces = [logits[leader]]
                normalizers = None
                if depth:
                    begin = groups + i * (width - 1)
                    tail = slice(begin, begin + width - 1)
                    pieces.append(logits[tail])
                    normalizers = [stats[leader], stats[tail]]
                values, tokens = trie.topk_logprobs(
                    pieces, prefix[request], depth, width, normalizers
                )
                if final:
                    outputs.append(
                        select_final_topk(cum[request], values, tokens, width)
                    )
                    continue
                selected = joint_select(
                    cum[request],
                    values,
                    tokens,
                    stops,
                    width,
                    num_output_candidates=width,
                )
                next_prefix = trie.advance_prefixes(
                    prefix[request], selected.parent_idx, selected.next_tokens, depth
                )
                mapping = None
                if depth == 1:
                    mapping = remap_kv_mapping(
                        kv,
                        rows[request],
                        selected.parent_idx,
                        prefix_len=128,
                        seq_len=129,
                    )
                outputs.append((selected, next_prefix, mapping))
            return outputs

        selected = try_select_single_trie(
            metadata=meta,
            prepared_only=True,
            leader_logits=logits[:groups],
            vocab_logits=raw,
            leader_rows=list(range(groups)),
            tail_logits=None if depth == 0 else logits[groups:],
            tail_starts=None
            if depth == 0
            else [i * (width - 1) for i in range(groups)],
            beam_widths=[width] * groups,
            cum_logprobs=cum,
            prefix_codes=prefix,
            depth=depth,
            final=final,
            codebook_size=c,
            token_start=start + depth * c,
            child_masks=mask,
            sparse_csr=csr,
            req_to_token=kv if depth == 1 else None,
            kv_rows=rows if depth == 1 else None,
            kv_starts=[128] * groups if depth == 1 else None,
            kv_len=int(depth == 1),
        )
        if selected is None:
            marker.skip("No matching cooperative trie selector")
        return selected

    return marker.do_bench(
        run,
        input_args=(x, weight, depths, prefix, cum, kv, rows),
        use_cuda_graph=True,
        replay_iters=100,
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
