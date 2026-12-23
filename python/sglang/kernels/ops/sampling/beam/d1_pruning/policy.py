# SPDX-License-Identifier: Apache-2.0
"""Choose exact D1 layouts at beam graph preparation time, on CPU."""

from __future__ import annotations

from sglang.kernels.ops.gemm.beam.tiles import LM_HEAD_TILE_M, num_tiles
from sglang.kernels.ops.sampling.beam.d1_pruning.graph import (
    BATCHED_MAJORS,
    _sid_tiles,
    retained_rows,
)

Layout = tuple[tuple[int, ...], tuple[int, ...]]


def admit_batch(widths, depths, vocab, token_start, codes, major) -> bool:
    """Profitability only. The strict GPU certificate still decides every repair.

    SM90 and SM100 retain complete two-CTA clusters. Require two clusters
    of savings and at least 1/5 of the whole projection, including D2.
    These are conservative OneRec replay heuristics, not correctness limits.
    """
    skipped = sum(
        w - retained_rows(w, major)
        for w, d in zip(widths, depths, strict=True)
        if d == 1
    )
    tiles = num_tiles(vocab)
    remaining = tiles - len(_sid_tiles(token_start, codes))
    return (
        skipped >= 4 * LM_HEAD_TILE_M and 5 * skipped * remaining >= sum(widths) * tiles
    )


def capture_layouts(rows: set[int], fixed: int | None, major: int):
    """Try single requests first, then batches with an exact total row bucket.

    With variable widths, use standalone buckets as candidate request widths
    to avoid enumerating all partitions of a captured size.
    """
    widths = (
        [fixed]
        if fixed
        else sorted((w for w in rows if 2 * LM_HEAD_TILE_M < w <= 2048), reverse=True)
    )
    for w in widths:
        if w in rows:
            yield (w,), (1,)
    if major not in BATCHED_MAJORS:
        return

    # Favor fewer, wider groups before considering larger batches.
    choices = sorted(
        ((n // w, w) for n in rows for w in widths if n > w and n % w == 0),
        key=lambda item: (item[0], -item[1]),
    )
    for count, w in choices:
        yield (w,) * count, (1,) * count
    if not fixed:
        for a in widths:
            for b in widths:
                if a != b and a + b in rows:
                    yield (a, b), (1, 1)
                    yield (a, b), (1, 2)
                    yield (a, b), (2, 1)
    for count, w in choices:
        for first in (1, 2):
            yield (
                (w,) * count,
                tuple(first if i % 2 == 0 else 3 - first for i in range(count)),
            )
