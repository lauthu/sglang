# SPDX-License-Identifier: Apache-2.0
"""Exhaustive beam oracles for cooperative selection tests.

Sort the entire input with stable PyTorch operations. No tile screening,
packed keys, precomputed indices, or kernel workspace are shared with the
implementation. Tests use the same row normalizers to isolate ranking.
"""

from itertools import accumulate, pairwise

import torch

from sglang.kernels.ops.sampling.beam.common import CuteTrieSelection


def _rows(leader, tail, group, leader_rows, tail_starts, n):
    head = leader[leader_rows[group] : leader_rows[group] + 1]
    if n == 1:
        return head.float()
    start = tail_starts[group]
    return torch.cat((head, tail[start : start + n - 1])).float()


def _remap(table, rows, starts, length, offsets, parents):
    if not length:
        return None, None
    old, new = [], []
    for i, (lo, hi) in enumerate(pairwise(offsets)):
        cols = slice(starts[i], starts[i] + length)
        ids = rows[lo:hi]
        before = table[ids, cols]
        after = before[parents[lo:hi]]
        table[ids, cols] = after
        old.append(before)
        new.append(after)
    return torch.cat(old), torch.cat(new)


def _csr_mask(prefix, csr, c):
    # Materialize the original C-wide mask, including missing and empty rows.
    # Duplicate entries in the CSR describe the same candidate.
    keys, offsets, values, degree = csr
    pair = prefix[:, 0] * c + prefix[:, 1]
    row = torch.searchsorted(keys.long(), pair).clamp_max(len(keys) - 1)
    pos = offsets[row, None].long() + torch.arange(degree, device=prefix.device)
    valid = (keys[row, None] == pair[:, None]) & (pos < offsets[row + 1, None])
    r, i = valid.nonzero(as_tuple=True)
    mask = torch.zeros((len(prefix), c), dtype=torch.bool, device=prefix.device)
    mask[r, values[pos[r, i]].long()] = True
    return mask


def reference_trie(
    *,
    leader_logits,
    leader_normalizer,
    leader_rows,
    beam_widths,
    cum_logprobs,
    prefix_codes,
    depth,
    final,
    codebook_size,
    token_start,
    child_masks,
    sparse_csr=None,
    tail_logits=None,
    tail_normalizer=None,
    tail_starts=None,
    req_to_token=None,
    kv_rows=None,
    kv_starts=None,
    kv_len=0,
):
    c = codebook_size
    offsets = list(accumulate(beam_widths, initial=0))
    row_offsets = offsets if depth else list(range(len(offsets)))
    tokens, parents, scores, prefixes = [], [], [], []
    for g, w in enumerate(beam_widths):
        lo, hi = row_offsets[g : g + 2]
        prior = cum_logprobs[lo:hi, None]
        prefix = prefix_codes[lo:hi]
        x = _rows(leader_logits, tail_logits, g, leader_rows, tail_starts, hi - lo)
        norm = _rows(
            leader_normalizer, tail_normalizer, g, leader_rows, tail_starts, hi - lo
        )
        if sparse_csr is not None:
            valid = _csr_mask(prefix, sparse_csr, c)
        elif depth:
            row = prefix[:, 0] if depth == 1 else prefix[:, 0] * c + prefix[:, 1]
            valid = child_masks[row]
        else:
            valid = child_masks
        # Sort before normalization. Distinct logits can round to equal scores,
        # in which case the global sort must preserve local logit order.
        raw = x.masked_fill(~valid, -torch.inf)
        if depth:
            ids = raw.argsort(dim=1, descending=True, stable=True)[:, :w]
        else:
            # D0 ranks one root, padding with just enough masked positions.
            padding = min(w, c) - valid.sum()
            eligible = valid | ((~valid).cumsum(1) <= padding)
            ids = eligible.nonzero(as_tuple=True)[1][None, :]
        values = raw.gather(1, ids)
        fallback = valid.long().argmax(1, keepdim=True)
        use_first = values.isneginf()
        if not depth:
            # A dead root keeps its masked legal children.
            use_first &= ~prior.isneginf() | ~valid.gather(1, ids)
        ids = torch.where(use_first, fallback, ids)
        score = prior + ((values - norm[:, :1]) - norm[:, 1:2])
        score.masked_fill_(values.isneginf() | prior.isneginf(), -torch.inf)
        key = score if depth else values
        picked = key.flatten().argsort(descending=True, stable=True)[:w]
        parent = picked // ids.shape[1]
        code = ids.flatten()[picked]
        live = score.flatten()[picked]
        if len(code) < w:
            pad = w - len(code)
            code = torch.cat((code, code[:1].expand(pad)))
            parent = torch.nn.functional.pad(parent, (0, pad))
            live = torch.nn.functional.pad(live, (0, pad), value=-torch.inf)
        tokens.append(code + token_start)
        parents.append(parent)
        scores.append(live)
        if not final:
            prefixes.append(torch.cat([prefix[parent], code[:, None]], dim=1))
    parents = torch.cat(parents)
    old, new = _remap(req_to_token, kv_rows, kv_starts, kv_len, offsets, parents)
    return CuteTrieSelection(
        torch.cat(tokens),
        parents,
        torch.cat(scores),
        torch.cat(prefixes) if prefixes else None,
        old,
        new,
        offsets,
        row_offsets,
    )
