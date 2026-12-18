# SPDX-License-Identifier: Apache-2.0
"""Exhaustive beam oracles for cooperative selection tests.

Sort the entire input with stable PyTorch operations. No tile screening,
packed keys, precomputed indices, or kernel workspace are shared with the
implementation. Tests use the same row normalizers to isolate ranking.
"""

from itertools import accumulate

import torch

from sglang.kernels.ops.sampling._single_beam import (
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
    for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        cols = slice(starts[i], starts[i] + length)
        ids = rows[lo:hi]
        before = table[ids, cols]
        after = before[parents[lo:hi]]
        table[ids, cols] = after
        old.append(before)
        new.append(after)
    return torch.cat(old), torch.cat(new)


def _csr_slots(prefix, csr, c):
    keys, offsets, values, degree = csr
    # Keep the first physical slot of each repeated child. Missing rows
    # and duplicate slots participate in -inf tie ordering.
    pair = prefix[:, 0] * c + prefix[:, 1]
    row = torch.searchsorted(keys.long(), pair).clamp_max(len(keys) - 1)
    slots = torch.arange(max(32, 1 << degree.bit_length()), device=prefix.device)
    pos = offsets[row, None].long() + slots
    valid = (keys[row, None] == pair[:, None]) & (pos < offsets[row + 1, None])
    codes = torch.nn.functional.pad(values.long(), (0, 1))[pos.clamp_max(len(values))]
    codes.masked_fill_(~valid, 0)
    valid[:, 1:] &= codes[:, 1:] != codes[:, :-1]
    return codes, valid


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
            codes, valid = _csr_slots(prefix, sparse_csr, c)
            x = x.gather(1, codes)
        else:
            valid = child_masks
            if depth:
                row = prefix[:, 0] if depth == 1 else prefix[:, 0] * c + prefix[:, 1]
                valid = valid[row]
            codes = torch.arange(c, device=x.device).expand_as(x)
        raw = x.masked_fill(~valid, -torch.inf)
        score = prior + ((raw - norm[:, :1]) - norm[:, 1:2])
        score.masked_fill_(raw.isneginf() | prior.isneginf(), -torch.inf)
        if depth and w < raw.shape[1]:
            # Decide local membership on raw logits. Preserve the logits
            # themselves to distinguish a masked child from a dead parent.
            losers = raw.argsort(dim=1, descending=True, stable=True)[:, w:]
            score.scatter_(1, losers, -torch.inf)
        key = score if depth else raw
        # Every legal child occupies a slot, even at -inf. Only the first
        # gaps needed to reach the local top-k width participate in ties.
        # Extra gaps would displace legal children of a dead parent.
        padding = min(w, c) - valid.sum(1, keepdim=True, dtype=torch.int32)
        eligible = valid | ((~valid).cumsum(1, dtype=torch.int32) <= padding)
        slots = eligible.flatten().nonzero().flatten()
        order = key.flatten()[slots].argsort(descending=True, stable=True)
        picked = slots[order[:w]]
        parent = picked // raw.shape[1]
        code = codes.flatten()[picked]
        live = score.flatten()[picked]
        if sparse_csr is None:
            fallback = valid.long().argmax(1)[parent]
            use_first = key.flatten()[picked].isneginf() & (
                ~prior[parent, 0].isneginf() | ~valid.flatten()[picked]
            )
        else:
            fallback = codes[parent, 0]
            use_first = raw.flatten()[picked].isneginf()
        code = torch.where(use_first, fallback, code)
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
    leader_normalizer=None,
    tail_logits=None,
    tail_normalizer=None,
    tail_starts=None,
    req_to_token=None,
    kv_rows=None,
    kv_starts=None,
    kv_len=0,
):
    if first_step:
        from sglang.kernels.ops.sampling._cute_beam_row_stats import (
            compute_vocab_row_stats,
        )

        leader_normalizer = compute_vocab_row_stats(leader_logits)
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
        # Descending score, then parent, original logit and token ID.
        ids = x.argsort(dim=1, descending=True, stable=True)[:, :k]
        raw = x.gather(1, ids)
        score = prior + ((raw - norm[:, :1]) - norm[:, 1:2])
        score.masked_fill_(raw.isneginf() | prior.isneginf(), -torch.inf)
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
