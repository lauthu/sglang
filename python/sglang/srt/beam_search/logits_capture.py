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
"""Pre-sample capture of beam logits in the TP worker's forward path.

The sampler rewrites next_token_logits in place (temperature/softmax), and
the scheduler-side joint selection runs later, at the relay point -- so the
raw logits it needs are preserved here, before sampling.

A beam-only batch skips the sampler, which would have no reader. Nothing then
rewrites the logits, so the capture keeps views: list-indexed clones would sync
the host on the forward.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import msgspec

from sglang.srt.beam_search.batch_tail import is_beam_only_batch

if TYPE_CHECKING:
    import torch

    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class BeamLogitsCapture(msgspec.Struct):
    """The preserved raw logits, stashed on LogitsProcessorOutput.beam."""

    leader_logits: torch.Tensor  # leader rows: a pre-sample clone, a view if beam-only
    tail_logits: Optional[torch.Tensor] = None  # member rows' slice (decode)
    leader_rows: Optional[List[int]] = None  # leaders' batch indices (extend)
    leader_normalizer: Optional[torch.Tensor] = None
    tail_normalizer: Optional[torch.Tensor] = None
    # Unsampled beam-only K1 output in leader-first, member-tail order.
    projection_tile_stats: Optional[torch.Tensor] = None

    def ensure_normalizers(self, *, pack_tile_max: bool) -> None:
        """Finish a deferred LM-head reduction once if fused selection declines."""
        if self.projection_tile_stats is None:
            return
        from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats

        norm = merge_tile_stats(self.projection_tile_stats, pack_tile_max=pack_tile_max)
        n = self.leader_logits.shape[0]
        self.leader_normalizer, self.tail_normalizer = norm[:n], norm[n:]
        self.projection_tile_stats = None


def _copy_leader_rows(tensor: torch.Tensor, rows: List[int]) -> torch.Tensor:
    import torch

    if not rows:
        return tensor[:0].clone()
    start = rows[0]
    if all(row == start + index for index, row in enumerate(rows)):
        return tensor[start : start + len(rows)].clone(
            memory_format=torch.contiguous_format
        )
    if tensor.device.type == "cuda":
        indices = torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(
            tensor.device, non_blocking=True
        )
    else:
        indices = torch.tensor(rows, dtype=torch.int64, device=tensor.device)
    return tensor.index_select(0, indices)


def capture_pre_sample_logits(
    batch: Optional[ScheduleBatch],
    forward_batch: ForwardBatch,
    logits_output: Optional[LogitsProcessorOutput],
) -> None:
    """Decode: split the member tail off logits/hidden_states/positions and
    clone the leader rows. Extend: clone the leaders' rows. No-op otherwise.
    A beam-only batch keeps views."""
    if (
        batch is None
        or logits_output is None
        or logits_output.next_token_logits is None
    ):
        return
    if batch.beam_tail is not None:
        # Split off the reqs-aligned view: outside it the tail survives the
        # in-place sampling writes, but the leader rows do not, hence the clone.
        n = batch.beam_tail.num_base_rows
        logits = logits_output.next_token_logits
        logits_output.next_token_logits = logits[:n]
        normalizer = logits_output.beam_normalizer
        stats = logits_output.beam_tile_stats
        beam_only = is_beam_only_batch(batch)
        if stats is not None and not beam_only:
            # Mixed sampling requires copying only the beam rows before the
            # sampler runs. Finish normalization before splitting the views.
            from sglang.kernels.ops.gemm.trie_head_projection import merge_tile_stats

            normalizer = merge_tile_stats(
                stats, pack_tile_max=forward_batch.beam.trie_levels is None
            )
            stats = None
        if beam_only:
            # Unsampled, so views stay valid.
            logits_output.beam = BeamLogitsCapture(
                leader_logits=logits[:n],
                tail_logits=logits[n:],
                leader_normalizer=normalizer[:n] if normalizer is not None else None,
                tail_normalizer=normalizer[n:] if normalizer is not None else None,
                projection_tile_stats=stats,
            )
        else:
            leader_rows = [e.leader_idx for e in batch.beam_tail.entries]
            logits_output.beam = BeamLogitsCapture(
                leader_logits=_copy_leader_rows(logits, leader_rows),
                tail_logits=logits[n:],
                leader_normalizer=(
                    _copy_leader_rows(normalizer, leader_rows)
                    if normalizer is not None
                    else None
                ),
                tail_normalizer=(
                    normalizer[n:].clone() if normalizer is not None else None
                ),
            )
        logits_output.beam_normalizer = None
        logits_output.beam_tile_stats = None
        if logits_output.hidden_states is not None:
            logits_output.hidden_states = logits_output.hidden_states[:n]
        forward_batch.positions = forward_batch.positions[:n]
    elif forward_batch.forward_mode.is_extend():
        # The leaders' first selection reads these prefill logits at the
        # relay point, after sampling -- clone before it clobbers them.
        leader_rows = [i for i, r in enumerate(batch.reqs) if r.beam_group is not None]
        if leader_rows:
            normalizer = logits_output.beam_normalizer
            if is_beam_only_batch(batch):
                logits_output.beam = BeamLogitsCapture(
                    leader_logits=logits_output.next_token_logits,
                    leader_rows=leader_rows,
                    leader_normalizer=normalizer,
                )
            else:
                logits_output.beam = BeamLogitsCapture(
                    leader_logits=_copy_leader_rows(
                        logits_output.next_token_logits, leader_rows
                    ),
                    leader_rows=leader_rows,
                    leader_normalizer=(
                        _copy_leader_rows(normalizer, leader_rows)
                        if normalizer is not None
                        else None
                    ),
                )
            logits_output.beam_normalizer = None
