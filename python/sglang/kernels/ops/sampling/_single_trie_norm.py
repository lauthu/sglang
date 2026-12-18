# SPDX-License-Identifier: Apache-2.0
"""Calibrate the cooperative trie reductions against the installed operators."""

from __future__ import annotations

import logging
from functools import cache

import torch

from sglang.kernels.ops.sampling._single_beam import supported_arch

logger = logging.getLogger(__name__)
TRIE_CHUNK_SIZE = 8192
_CHECKED: dict[tuple[torch.device, int], bool] = {}


def supports_trie_norm(vocab: int) -> bool:
    """The tiled BF16 load must match the vector width of row_logsumexp."""
    tail = vocab % TRIE_CHUNK_SIZE
    return 0 < vocab < 2**31 and vocab % 16 == 0 and (not tail or tail > 1024)


def trie_norm_ready(device: torch.device, vocab: int) -> bool:
    """The decode path only reads the result, including during graph capture."""
    return _CHECKED.get((device, vocab), False)


@cache
def _probe(device):
    from sglang.kernels.ops.sampling._cute_beam import compile_beam
    from sglang.kernels.ops.sampling._cute_trie_norm import TrieNormProbe

    pack = 2 if torch.cuda.get_device_capability(device)[0] >= 10 else 1
    return compile_beam(TrieNormProbe(pack).check, 5, device)


def _calibrate(device, vocab, row_logsumexp):
    kernel = _probe(device)
    if kernel is None:
        return False
    # Keep startup memory bounded even when the model has a large vocabulary.
    gen = torch.Generator(device=device).manual_seed(1218)
    rows = 128
    pairs = torch.randn(
        (rows * 256, 4), generator=gen, device=device, dtype=torch.float32
    )
    pairs[:, ::2] = pairs[:, ::2].mul(5).add(8).bfloat16().float()
    pairs[:, 1::2].abs_().mul_(3)
    mx, lse, my, lsy = pairs.unbind(1)
    top = torch.maximum(mx, my)
    merged = torch.logaddexp(lse + mx - top, lsy + my - top)
    ref = torch.stack((top, merged), dim=1)
    actual = torch.empty_like(ref)
    sizes = {min(TRIE_CHUNK_SIZE, vocab), vocab % TRIE_CHUNK_SIZE}
    for size in sorted(sizes - {0}):
        x = torch.randn(
            (rows, size), generator=gen, device=device, dtype=torch.bfloat16
        )
        x[0].fill_(-torch.inf)
        x[1::3].mul_(7)
        x[2::3].sub_(10)
        x[2::3, 0] = 0
        expected = torch.stack(row_logsumexp(x), dim=1)
        norm = torch.empty((rows, 2), device=device, dtype=torch.float32)
        kernel.launch(
            [x.data_ptr(), norm.data_ptr(), size, pairs.data_ptr(), actual.data_ptr()],
            (rows, 1),
            cooperative=False,
        )
        if not torch.equal(norm.view(torch.int32), expected.view(torch.int32)):
            return False
    return torch.equal(actual.view(torch.int32), ref.view(torch.int32))


def prepare_trie_norm(device: torch.device, vocab: int, row_logsumexp) -> bool:
    """Warm only supported layouts. A failed check leaves selection disabled."""
    if (
        device.type != "cuda"
        or not supports_trie_norm(vocab)
        or not torch.cuda.is_available()
        or device.index not in (None, torch.cuda.current_device())
        or not supported_arch()
    ):
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = device, vocab
    if key not in _CHECKED:
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            _CHECKED[key] = _calibrate(device, vocab, row_logsumexp)
        except (OSError, RuntimeError) as exc:
            logger.warning(
                "Failed to calibrate trie normalization on %s: %s", device, exc
            )
            _CHECKED[key] = False
    return _CHECKED[key]
