# SPDX-License-Identifier: Apache-2.0
"""Compare full-width beam results for paired requests outside timed regions.

Use one accumulator per benchmark cell. Pair the same inputs, model, batch
layout and generation parameters. Sequences include every emitted token.
Agreement measures drift from a baseline and requires no relevance labels.

For replies keyed by the same request and input fingerprint, after verifying
identical generation settings and full request coverage::

    metric = BeamAgreement()
    for key in reference:
        metric.update(reference[key]["meta_info"]["beam_results"],
                      candidate[key]["meta_info"]["beam_results"], beam_width=width)
    print(metric.summary())
"""

import math
import statistics
import struct
from collections import Counter, defaultdict, deque
from collections.abc import Sequence


class BeamAgreement:
    """Accumulate ranks, candidate overlap and score error for complete beams.

    Pass each reply's meta_info["beam_results"] to update. Overlap counts
    occurrences, so duplicate IDs cannot inflate coverage. At each cutoff
    only requests returning at least that many beams participate.
    """

    def __init__(self, cutoffs=(10, 100)):
        cutoffs = tuple(cutoffs)
        if any(type(k) is not int or k < 1 for k in cutoffs):
            raise ValueError("Rank cutoffs must be positive integers")
        self._heads = {k: Counter() for k in cutoffs}
        self._counts = Counter()
        self._first_diff = []
        self._worst_overlap = 1.0
        self._overlap_sum = 0.0
        self._max_error = 0.0
        self._max_rank_shift = 0

    def update(
        self, reference: Sequence[dict], candidate: Sequence[dict], *, beam_width: int
    ):
        if (
            beam_width <= 0
            or len(reference) != beam_width
            or len(candidate) != beam_width
        ):
            raise ValueError("Both results must contain the full requested beam width")

        def unpack(beams):
            ids = [tuple(b["output_ids"]) for b in beams]
            scores = [float(b["meta_info"]["sequence_score"]) for b in beams]
            if not all(map(math.isfinite, scores)):
                raise ValueError("Beam scores must be finite")
            return ids, scores

        expected, scores = unpack(reference)
        actual, observed = unpack(candidate)
        differences = [i for i, (x, y) in enumerate(zip(expected, actual), 1) if x != y]
        if differences:
            self._first_diff.append(differences[0])

        # Match by complete token sequence in occurrence order. Comparing scores
        # at the same rank would conflate a reordering with numerical error.
        pending = defaultdict(deque)
        for rank, (seq, score) in enumerate(zip(expected, scores)):
            pending[seq].append((rank, score))
        matched = score_changes = 0
        for rank, (seq, score) in enumerate(zip(actual, observed)):
            if pending[seq]:
                old_rank, value = pending[seq].popleft()
                self._max_rank_shift = max(self._max_rank_shift, abs(rank - old_rank))
                matched += 1
                score_changes += struct.pack("d", score) != struct.pack("d", value)
                self._max_error = max(self._max_error, abs(score - value))

        overlap = matched / beam_width
        self._worst_overlap = min(self._worst_overlap, overlap)
        self._overlap_sum += overlap
        self._counts.update(
            requests=1,
            beams=beam_width,
            top1_matches=int(expected[0] == actual[0]),
            ordered_matches=int(not differences),
            multiset_matches=int(matched == beam_width),
            rank_matches=beam_width - len(differences),
            matched_beams=matched,
            changed_scores=score_changes,
            requests_with_score_changes=int(score_changes > 0),
            bitwise_matches=int(not differences and not score_changes),
        )
        for k, counts in self._heads.items():
            if k <= beam_width:
                common = Counter(expected[:k]) & Counter(actual[:k])
                counts.update(
                    requests=1,
                    matched_beams=sum(common.values()),
                    ordered_matches=int(expected[:k] == actual[:k]),
                )

    def summary(self) -> dict:
        """Return counts and fractions, omitting cutoffs with no eligible requests.

        Overlap and rank agreement weight beams equally. First-changed ranks
        are one-based and conditional on an order change. Score error compares
        only matched sequences, as does the maximum rank shift. Reordered
        requests have identical membership and may also have score changes.
        Bitwise matches require ordered tokens and
        identical binary64 values for the returned sequence scores.
        """
        c = self._counts
        if not c["requests"]:
            raise ValueError("No paired requests")
        return {
            **c,
            "membership_changed_requests": c["requests"] - c["multiset_matches"],
            "reordered_requests": c["multiset_matches"] - c["ordered_matches"],
            "score_only_requests": c["ordered_matches"] - c["bitwise_matches"],
            "max_rank_shift": self._max_rank_shift if c["matched_beams"] else None,
            "top1_agreement": c["top1_matches"] / c["requests"],
            "ordered_agreement": c["ordered_matches"] / c["requests"],
            "multiset_agreement": c["multiset_matches"] / c["requests"],
            "bitwise_agreement": c["bitwise_matches"] / c["requests"],
            "overlap": c["matched_beams"] / c["beams"],
            "mean_request_overlap": self._overlap_sum / c["requests"],
            "min_request_overlap": self._worst_overlap,
            "rank_agreement": c["rank_matches"] / c["beams"],
            "first_changed_rank": min(self._first_diff, default=None),
            "median_first_changed_rank": (
                statistics.median(self._first_diff) if self._first_diff else None
            ),
            "max_abs_score_error": self._max_error if c["matched_beams"] else None,
            "topk": {
                k: {
                    **head,
                    "ordered_agreement": head["ordered_matches"] / head["requests"],
                    "overlap": head["matched_beams"] / (k * head["requests"]),
                }
                for k, head in self._heads.items()
                if head["requests"]
            },
        }
