# SPDX-License-Identifier: Apache-2.0
import unittest

from sglang.test.beam_agreement import BeamAgreement
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def beam(last, score=0.0):
    return {"output_ids": [1, 2, last], "meta_info": {"sequence_score": score}}


class TestBeamAgreement(CustomTestCase):
    def test_tail_replacement_and_reordering_have_different_impact(self):
        a, b, c, d = map(beam, range(4))
        metric = BeamAgreement((2, 4))
        metric.update([a, b, c], [a, c, b], beam_width=3)
        metric.update([a, b, c, d], [a, b, c, c], beam_width=4)
        result = metric.summary()
        self.assertEqual(result["top1_matches"], 2)
        self.assertEqual(result["ordered_matches"], 0)
        self.assertEqual(result["multiset_matches"], 1)
        self.assertEqual(result["rank_matches"], 4)
        self.assertEqual(result["membership_changed_requests"], 1)
        self.assertEqual(result["reordered_requests"], 1)
        self.assertEqual(result["max_rank_shift"], 1)
        self.assertEqual(result["overlap"], 6 / 7)
        self.assertEqual(result["mean_request_overlap"], 0.875)
        self.assertEqual(result["min_request_overlap"], 0.75)
        self.assertEqual(result["median_first_changed_rank"], 3)
        self.assertEqual(result["topk"][2]["overlap"], 0.75)
        self.assertEqual(result["topk"][4]["requests"], 1)

    def test_score_matching_follows_sequence_and_duplicate_occurrence(self):
        metric = BeamAgreement()
        metric.update(
            [beam(1), beam(2), beam(1, -2)],
            [beam(2), beam(1, -0.0), beam(1, -3)],
            beam_width=3,
        )
        result = metric.summary()
        self.assertEqual(result["top1_matches"], 0)
        self.assertEqual(result["changed_scores"], 2)
        self.assertEqual(result["max_abs_score_error"], 1)
        self.assertEqual(result["matched_beams"], 3)
        self.assertEqual(result["topk"], {})

    def test_score_only_drift_preserves_order(self):
        metric = BeamAgreement(iter([2]))
        ref = [beam(1), beam(2, -1)]
        metric.update(ref, ref, beam_width=2)
        metric.update(ref, [beam(1), beam(2, -1.25)], beam_width=2)
        result = metric.summary()
        self.assertEqual(result["bitwise_agreement"], 0.5)
        self.assertEqual(result["score_only_requests"], 1)
        self.assertEqual(result["reordered_requests"], 0)
        self.assertEqual(result["top1_agreement"], 1)
        self.assertEqual(result["ordered_agreement"], 1)
        self.assertEqual(result["multiset_agreement"], 1)
        self.assertEqual(result["topk"][2]["ordered_agreement"], 1)
        self.assertIsNone(result["median_first_changed_rank"])

    def test_invalid_samples_do_not_change_denominators(self):
        metric = BeamAgreement()
        with self.assertRaises(ValueError):
            BeamAgreement([1.5])
        for bad in ([], [beam(1, float("nan"))]):
            with self.assertRaises(ValueError):
                metric.update([beam(1)], bad, beam_width=1)
        metric.update([beam(1)], [beam(2)], beam_width=1)
        self.assertEqual(metric.summary()["requests"], 1)
        self.assertIsNone(metric.summary()["max_abs_score_error"])


if __name__ == "__main__":
    unittest.main()
