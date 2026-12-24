# SPDX-License-Identifier: Apache-2.0
"""Int64 arguments shared by host packers and CuTe kernels.

The header is followed by inline records or a pointer to a device table.
For indirect trie decode, the table ends with the CTA boundaries and the
argument after the table pointer gives the number of requests.
The kernel specializes on the argument tuple length.

Group slot names are absolute indices in the first inline record. Add
group * STRIDE for later groups. Device records start at slot zero, so
subtract HEADER for table access. Unused inline records are zero.
Addresses are in bytes. Pitches, strides and offsets count elements.
"""

from sglang.kernels.ops.sampling.beam.common import BLOCK, INLINE_GROUPS


class TrieDecodeArgs:
    """D1 and D2 use compact logits and online LSE pairs."""

    (
        LOGITS,
        STATS,
        PTR,
        CHILDREN,
        RANK,
        REQ_TO_TOKEN,
        TOKENS,
        PARENTS,
        SCORES,
        OUT_PREFIX,
        OLD_KV,
        NEW_KV,
        STATE,
        WINNERS,
        KEYS,
        RAW,
        RAW_WINNERS,
        KV_PITCH,
        CODEBOOK_SIZE,
        KEY_STRIDE,
        TOKEN_START,
        TILES_PER_ROW,
    ) = range(22)
    STRIDE = 8
    PREFIX, PRIOR, KV_ROWS, WIDTH, LEADER, TAIL, KV_START, OFFSET = range(
        TILES_PER_ROW + 1, TILES_PER_ROW + 1 + STRIDE
    )
    HEADER = PREFIX
    COUNT = HEADER + INLINE_GROUPS * STRIDE


class TriePrefillArgs:
    """D0 reads one full vocabulary row per request."""

    (
        LOGITS,
        CHILDREN,
        MASK,
        TOKENS,
        PARENTS,
        SCORES,
        OUT_PREFIX,
        STATE,
        WINNERS,
        KEYS,
        PARTIAL,
        VOCAB_SIZE,
        CODEBOOK_SIZE,
        MAX_DEGREE,
        TOKEN_START,
    ) = range(15)
    STRIDE = 4
    PRIOR, LEADER, WIDTH, OFFSET = range(TOKEN_START + 1, TOKEN_START + 1 + STRIDE)
    HEADER = PRIOR
    COUNT = HEADER + INLINE_GROUPS * STRIDE


NATIVE_ITEMS_PER_THREAD = 64
NATIVE_STEP = NATIVE_ITEMS_PER_THREAD * BLOCK


def native_steps(vocab: int) -> int:
    """D0 stores one FP32 (max, shifted sum) pair per row reduction step."""
    return (vocab + NATIVE_STEP - 1) // NATIVE_STEP


class VocabArgs:
    """Full-vocabulary prefill and decode, with optional EOS results."""

    (
        LOGITS,
        OLD_KV,
        NEW_KV,
        KV_LEN,
        KV_PITCH,
        TOKENS,
        PARENTS,
        SCORES,
        COUNTS,
        TOTAL_WIDTH,
        LOGIT_PITCH,
    ) = range(11)
    STRIDE = 10
    WIDTH, LEADER, TAIL, STOP_COUNT, STOPS, PRIOR, KV_ROWS, TABLE, SCRATCH, OFFSET = (
        range(LOGIT_PITCH + 1, LOGIT_PITCH + 1 + STRIDE)
    )
    HEADER = WIDTH
    COUNT = HEADER + INLINE_GROUPS * STRIDE
