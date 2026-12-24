# SPDX-License-Identifier: Apache-2.0
"""Exact D1 pruning in a leader-first trie decode batch, including final D2."""

from __future__ import annotations

import torch

from sglang.kernels.ops.sampling.beam.d1_pruning.graph import _padded, _ProjectionGraph


def _packed_rows(widths, depths):
    """Pack D1 groups first and D2 groups last. Keep parent order within each."""
    rows = {1: [], 2: []}
    tail = len(widths)
    for leader, (width, depth) in enumerate(zip(widths, depths, strict=True)):
        rows[depth].append(leader)
        rows[depth].extend(range(tail, tail + width - 1))
        tail += width - 1
    return rows[1] + rows[2]


def _shifts(physical, device):
    """Static counterpart of rank_and_gather's four shift bytes per word."""
    packed = bytearray(_padded(len(physical)))
    for i, row in enumerate(physical):
        word = (i >> 6) * 16 + ((i >> 4) & 1) * 8 + (i & 7)
        lane = ((i >> 3) & 1) | ((i >> 4) & 2)
        delta = row ^ i
        packed[4 * word + lane] = ((delta >> 3) & 1) | ((delta >> 4) & 2)
    return torch.frombuffer(packed, dtype=torch.int32).to(device)


class BatchD1ProjectionGraph(_ProjectionGraph):
    """Batched D1 projection, with request-local certificates and repairs."""

    def __init__(
        self, weight, widths, depths, token_start, metadata, *, workspace=None
    ):
        from sglang.kernels.ops.gemm.beam.d1_projection import bind_shifted_projection

        if len(widths) < 2:
            raise ValueError("Batched D1 projection requires at least two groups")
        super().__init__(weight, widths, depths, token_start, metadata, workspace)
        device = weight.device
        major = self.major
        d1 = [w for w, depth in zip(widths, depths, strict=True) if depth == 1]
        physical = _packed_rows(widths, depths)
        self.source = torch.tensor(physical, device=device, dtype=torch.int32)

        def project(rows, weights, stats, sid_start):
            # SM100 does not need Hopper's physical-row lane corrections.
            shifts = _shifts(physical[rows], device) if major == 9 else None
            return bind_shifted_projection(
                self.hidden[rows],
                weights,
                stats,
                self.logits,
                self.source[rows],
                sid_start,
                shifts,
                major,
            )

        self._build(d1, token_start, metadata, project)

    def replay(self, hidden, prefixes, priors):
        torch.index_select(hidden, 0, self.source, out=self.hidden)
        torch.cat(tuple(prefixes), out=self.prefix)
        torch.cat(tuple(priors), out=self.prior)
        self._graph.replay()
        return self.logits, self.stats
