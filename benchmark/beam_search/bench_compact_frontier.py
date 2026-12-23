"""Fixed-logit D2 selection benchmark for three-level SID tries."""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang.srt.beam_search.joint_select import joint_select, select_final_topk
from sglang.srt.beam_search.trie_config import (
    TrieOutputHeadConfig,
    compact_frontier_width,
)
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint

# W, C, R. These are synthetic catalogs at the indicated workload shapes.
CASES = {
    "qrp": (1800, 256, 256),
    "sparse-800": (2000, 8192, 800),
    "sparse-1500": (2000, 8192, 1500),
    "onerec-recif": (2000, 8192, 6847),
}


def make_trie(size, roots, device):
    # Exercise the production CSR loader, including sparse last-level lookup.
    # Give each prefix a sorted window of children at a different offset.
    def edges(count, fanout):
        start = torch.randint(size - fanout + 1, (count, 1), dtype=torch.int32)
        ids = start + torch.arange(fanout, dtype=torch.int32)
        return torch.arange(count + 1, dtype=torch.int32) * fanout, ids.flatten()

    root_ids = torch.randperm(size)[:roots].sort().values
    ab_offsets, b = edges(roots, 248 if size == 256 else 64)
    abc_offsets, c = edges(b.numel(), 16 if size == 256 else 4)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "trie.safetensors")
        save_file(
            {
                "root_token_ids": root_ids,
                "level1_offsets": ab_offsets,
                "level1_token_ids": b,
                "level2_offsets": abc_offsets,
                "level2_token_ids": c,
            },
            path,
        )
        return BeamTrieConstraint.load(TrieOutputHeadConfig(path, 0, size, 3), device)


def inputs(rows, size, device, tied):
    # Fix both logits and normalizers before slicing. The other two codebooks
    # have zero logits in this synthetic full vocabulary.
    x = torch.zeros(rows, size) if tied else torch.randn(rows, size)
    log_z = (x.exp().sum(dim=1) + 2 * size).log()
    return x.to(device), torch.stack((torch.zeros_like(log_z), log_z), dim=1).to(device)


def check_equal(native, compact, depth):
    for name, x, y in zip(("parents", "SIDs", "scores"), native, compact, strict=True):
        if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
            raise AssertionError(f"{depth} ordered {name} differ")
    if not torch.isfinite(native[2]).all():
        raise AssertionError(f"{depth} returned an invalid candidate")


def measure(select, width, active, warmup, iterations, device):
    # Alternate execution order so each mode experiences both positions.
    samples = {"native": [], "compact": []}
    modes = [("native", width), ("compact", active)]
    for i in range(warmup + iterations):
        for name, rows in modes:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            select(rows)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if i >= warmup:
                samples[name].append((time.perf_counter() - start) * 1000)
        modes.reverse()
    return {name + "_d2_ms": statistics.median(t) for name, t in samples.items()}


def run(trie, width, active, device, tied, args):
    size = trie.config.codebook_size
    stop = torch.empty(0, device=device, dtype=torch.int64)
    empty = torch.empty((1, 0), device=device, dtype=torch.int64)
    x, norm = inputs(1, size, device, tied)
    values, tokens = trie.topk_logprobs([x], empty, 0, width, [norm])
    d1 = joint_select(torch.zeros(1, device=device), values, tokens, stop, width)
    roots = trie.advance_prefixes(empty, d1.parent_idx, d1.next_tokens, 0)
    if not torch.equal(
        d1.new_cum_logprobs.isfinite(), torch.arange(width, device=device) < active
    ):
        raise AssertionError("D1 live roots must precede score-dead slots")

    x, norm = inputs(width, size, device, tied)

    def select(rows):
        # Leader and tail are scored separately as in the coordinator.
        prefix = roots[:rows]
        values, tokens = trie.topk_logprobs(
            [x[:1], x[1:rows]], prefix, 1, width, [norm[:1], norm[1:rows]]
        )
        d2 = joint_select(
            d1.new_cum_logprobs[:rows],
            values,
            tokens,
            stop,
            width,
            num_output_candidates=width,
            pad_parent_rows_to=width if rows < width else None,
        )
        ab = trie.advance_prefixes(prefix, d2.parent_idx, d2.next_tokens, 1)
        return d2.parent_idx, ab, d2.new_cum_logprobs

    native, compact = select(width), select(active)
    check_equal(native, compact, "D2")
    parents = compact[0]
    if parents.shape != (width,) or not ((0 <= parents) & (parents < active)).all():
        raise AssertionError("Expected W ordered winners from A input parents")

    # D3 resumes full width. Match the logical prefixes before reusing logits.
    y, y_norm = inputs(width, size, device, tied)

    def finish(_, ab, scores):
        values, tokens = trie.topk_logprobs(
            [y[:1], y[1:]], ab, 2, width, [y_norm[:1], y_norm[1:]]
        )
        d3 = select_final_topk(scores, values, tokens, width)
        sid = trie.advance_prefixes(ab, d3.parent_idx, d3.tokens, 2)
        return d3.parent_idx, sid, d3.cum_logprobs

    check_equal(finish(*native), finish(*compact), "D3")
    if not tied:
        return measure(select, width, active, args.warmup, args.iterations, device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be nonnegative and iterations must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    for name in args.case or CASES:
        torch.manual_seed(args.seed)
        width, size, roots = CASES[name]
        trie = make_trie(size, roots, device)
        active = compact_frontier_width(width, trie.level_cardinalities[0])
        run(trie, width, active, device, True, args)
        timings = run(trie, width, active, device, False, args)
        print(
            json.dumps(
                dict(
                    case=name,
                    device=args.device,
                    scope="eager_d2_selection",
                    seed=args.seed,
                    torch=torch.__version__,
                    beam_width=width,
                    codebook_size=size,
                    valid_roots=trie.level_cardinalities[0],
                    active_width=active,
                    d3_width=width,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    fixed_logit_bitwise=True,
                    tied_bitwise=True,
                    **timings,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
