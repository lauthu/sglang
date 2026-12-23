# SPDX-License-Identifier: Apache-2.0
"""Exhaustive beam oracles for cooperative selection tests.

Sort the entire input with stable PyTorch operations. No tile screening,
packed keys, precomputed indices, or kernel workspace are shared with the
implementation. Tests use the same row normalizers to isolate ranking.
"""

from itertools import accumulate, pairwise

import torch

from sglang.kernels.ops.sampling.beam.common import (
    CuteTrieSelection,
    CuteVocabSelection,
)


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


def reference_vocab(
    *,
    leader_logits,
    leader_rows,
    beam_widths,
    cum_logprobs,
    first_step=False,
    final=False,
    stop_token_ids=None,
    tail_logits=None,
    tail_starts=None,
    req_to_token=None,
    kv_rows=None,
    kv_starts=None,
    kv_len=0,
):
    from sglang.srt.layers.logsumexp import row_logsumexp

    # Match the original tensor layout when Triton specializes its reduction.
    leader_normalizer = torch.stack(row_logsumexp(leader_logits), dim=1)
    tail_normalizer = (
        None if first_step else torch.stack(row_logsumexp(tail_logits), dim=1)
    )
    offsets = list(accumulate(beam_widths, initial=0))
    row_offsets = list(range(len(offsets))) if first_step else offsets
    active, finished, counts = [], [], []
    has_stops = (
        not final and stop_token_ids is not None and any(len(x) for x in stop_token_ids)
    )
    for g, w in enumerate(beam_widths):
        lo, hi = row_offsets[g : g + 2]
        x = _rows(leader_logits, tail_logits, g, leader_rows, tail_starts, hi - lo)
        norm = _rows(
            leader_normalizer, tail_normalizer, g, leader_rows, tail_starts, hi - lo
        )
        prior = cum_logprobs[lo:hi, None]
        stop = stop_token_ids[g] if has_stops else None
        k = 2 * w if has_stops and len(stop) else w
        # CUDA topk ranks all NaN encodings first. Stable argsort alone
        # can put negative NaNs last on its radix path.
        x = x.masked_fill(x.isnan(), torch.nan)
        # Descending score, then parent, original logit and token ID.
        ids = x.argsort(dim=1, descending=True, stable=True)[:, :k]
        raw = x.gather(1, ids)
        score = prior + ((raw - norm[:, :1]) - norm[:, 1:2])
        order = (
            (raw if first_step else score)
            .flatten()
            .argsort(descending=True, stable=True)[:k]
        )
        tokens = ids.flatten()[order]
        ranked = (tokens, order // ids.shape[1], score.flatten()[order])
        if not has_stops:
            active.append(ranked)
            continue
        eos = torch.isin(tokens, stop)
        preceding = (~eos).long().cumsum(0) - (~eos).long()
        alive = (~eos) & (preceding < w)
        done = eos & (preceding < w)
        counts.append(torch.stack((alive.sum(), done.sum())))
        for result, mask, n in ((active, alive, w), (finished, done, 2 * w)):
            slots = mask.nonzero().flatten()
            result.append(
                tuple(
                    torch.nn.functional.pad(t[slots], (0, n - len(slots)))
                    for t in ranked
                )
            )
    tokens, parents, scores = (torch.cat(xs) for xs in zip(*active, strict=True))
    nf = ns = ft = fp = fs = None
    if has_stops:
        ns, nf = torch.stack(counts, dim=1).unbind(0)
        ft, fp, fs = (torch.cat(xs) for xs in zip(*finished, strict=True))
    old, new = _remap(
        req_to_token, kv_rows, kv_starts, 0 if final else kv_len, offsets, parents
    )
    return CuteVocabSelection(
        tokens,
        parents,
        scores,
        ns,
        ft,
        fp,
        fs,
        nf,
        old,
        new,
        offsets,
        [2 * p for p in offsets],
        row_offsets,
    )
