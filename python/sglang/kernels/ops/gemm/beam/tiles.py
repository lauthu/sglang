# SPDX-License-Identifier: Apache-2.0
"""LM-head tile layout shared with beam selection, independent of the GPU backend."""

# Both the projection and the selector use one packed LSE pair per tile.
LM_HEAD_TILE_M = 128
LM_HEAD_TILE_N = 128


def num_tiles(vocab_size: int) -> int:
    """Number of tiles per logical vocabulary row, including a partial last tile."""
    return (vocab_size + LM_HEAD_TILE_N - 1) // LM_HEAD_TILE_N
