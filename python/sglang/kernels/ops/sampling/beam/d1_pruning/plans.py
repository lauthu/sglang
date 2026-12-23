# SPDX-License-Identifier: Apache-2.0
"""D1 projection graphs belong to one decode runner. Replay never compiles or captures."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.sampling.beam.common import group_tensors, valid
from sglang.kernels.ops.sampling.beam.d1_pruning.batch import BatchD1ProjectionGraph
from sglang.kernels.ops.sampling.beam.d1_pruning.graph import (
    D1ProjectionGraph,
    D1Workspace,
    _preparation_errors,
    supports_layout,
    workspace_bytes,
)
from sglang.kernels.ops.sampling.beam.d1_pruning.policy import (
    Layout,
    admit_batch,
    capture_layouts,
)

logger = logging.getLogger(__name__)

MAX_GRAPHS = 16
WORKSPACE_BYTES = 1024 * 2**20


class D1ProjectionPlans:
    """One shared arena for serialized, pre-captured projections on the worker stream."""

    def __init__(self):
        self.rows: set[int] = set()
        self.weight = None
        self.token_start = None
        self.workspace = None
        self.graphs: dict[Layout, D1ProjectionGraph | BatchD1ProjectionGraph] = {}
        self.epoch = None

    def clear(self):
        """Invalidate all plans before updating weights, including in-place writes."""
        self.graphs.clear()
        self.workspace = None
        self.epoch = None

    def record(self, projection):
        # Called during model capture. Retain no borrowed activations.
        self.rows.add(len(projection.hidden))
        self.weight = projection.weight
        self.token_start = projection.token_start

    def prepare(
        self,
        metadata,
        epoch,
        *,
        fixed,
        budget_bytes=WORKSPACE_BYTES,
        max_graphs=MAX_GRAPHS,
    ):
        """Prepare all projection graphs once the model buckets and trie are ready."""
        self.clear()
        weight = self.weight
        if (
            weight is None
            or metadata is None
            or budget_bytes <= 0
            or max_graphs <= 0
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        vocab, hidden = weight.shape
        major, _ = torch.cuda.get_device_capability(weight.device)
        codes, start = metadata.codebook_size, self.token_start
        selected = {}
        for ws, ds in capture_layouts(self.rows, fixed, major):
            if len(selected) >= max_graphs:
                break
            if not supports_layout(ws, ds, hidden, vocab, start, codes, major):
                continue
            if len(ws) > 1 and not admit_batch(ws, ds, vocab, start, codes, major):
                continue
            size = workspace_bytes(ws, ds, hidden, vocab, start, codes, major)
            if size <= budget_bytes:
                selected[ws, ds] = size
        if not selected:
            return

        current = None
        try:
            self.workspace = D1Workspace(weight, max(selected.values()))
            self.epoch = epoch
            for current in selected:
                widths, depths = current
                if len(widths) == 1:
                    graph = D1ProjectionGraph(
                        weight, widths[0], start, metadata, workspace=self.workspace
                    )
                else:
                    graph = BatchD1ProjectionGraph(
                        weight,
                        widths,
                        depths,
                        start,
                        metadata,
                        workspace=self.workspace,
                    )
                self.graphs[current] = graph
        except _preparation_errors() as exc:
            # Preparation may have written shared buffers. Drop the whole set.
            self.clear()
            logger.warning(
                "D1 graph preparation failed for %s, using full K1: %s", current, exc
            )
            return
        logger.info(
            "Prepared %d D1 projection graphs in %.2f MiB of shared workspace.",
            len(self.graphs),
            self.workspace.nbytes / 2**20,
        )

    def project(
        self,
        hidden,
        weight,
        token_start,
        widths,
        depths,
        prefixes,
        priors,
        epoch,
    ):
        graph = self.graphs.get((widths, depths))
        if graph is None:
            return None
        device = weight.device
        if (
            epoch != self.epoch
            or token_start != self.token_start
            or self.weight.data_ptr() != weight.data_ptr()
            or self.weight.shape != weight.shape
            or self.weight.stride() != weight.stride()
            or self.weight.device != device
            or self.weight.dtype != weight.dtype
            or torch.cuda.is_current_stream_capturing()
            or self.workspace.stream != torch.cuda.current_stream(device)
            or not valid(hidden, device, torch.bfloat16, (sum(widths), weight.shape[1]))
        ):
            return None
        d1 = [w for w, d in zip(widths, depths, strict=True) if d == 1]
        prefixes = group_tensors(prefixes, d1, device, torch.int64, (1,))
        priors = group_tensors(priors, d1, device, torch.float32)
        if prefixes is None or priors is None:
            return None
        # Live replay failures must propagate. Never retry after a launch.
        return graph.replay(hidden, prefixes, priors)
