"""CPU checks for pre-sampling distribution metrics and their verdicts."""
import json
import math
import unittest

from tests.gpu.logits import compare_logits


class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("CPU PyTorch required for logit comparisons")
        cls.torch = torch

    def vector(self, *values):
        return self.torch.tensor(values, dtype=self.torch.float64, device="cpu")

    def test_kl_direction_total_variation_and_target_logprob(self):
        # The temperature-one softmax distributions are (3/4, 1/4) and (1/2, 1/2).
        ref = self.vector(math.log(3), 0)
        got = self.vector(2, 2)
        row = compare_logits(ref, got, target_id=1)
        self.assertAlmostEqual(row["kl_ref_actual"], 0.75 * math.log(1.5) + 0.25 * math.log(0.5))
        self.assertNotAlmostEqual(row["kl_ref_actual"], compare_logits(got, ref)["kl_ref_actual"])
        self.assertAlmostEqual(row["total_variation"], 0.25)
        self.assertEqual(row["target_id"], 1)
        self.assertAlmostEqual(row["reference_logprob"], math.log(0.25))
        self.assertAlmostEqual(row["actual_logprob"], math.log(0.5))
        self.assertAlmostEqual(row["logprob_delta"], math.log(2))
        self.assertAlmostEqual(row["reference_top1_probability"], 0.75)
        self.assertAlmostEqual(row["actual_top1_probability"], 0.5)
        json.dumps(row, allow_nan=False)

    def test_distribution_cannot_override_a_logit_failure(self):
        ref = self.vector(1, 2, 3)
        row = compare_logits(ref, ref + 5)
        self.assertFalse(row["passed"])
        self.assertFalse(row["numeric_passed"])
        self.assertTrue(row["top1_match"])
        self.assertEqual(row["review_reasons"], ["cosine", "relative_l2"])
        self.assertEqual(row["kl_ref_actual"], 0.)
        self.assertEqual(row["total_variation"], 0.)
        for key in ("target_id", "reference_logprob", "actual_logprob", "logprob_delta"):
            self.assertIsNone(row[key])

    def test_ties_and_close_winners_stay_under_review(self):
        ref, tied, close = self.vector(8, 8.00000001), self.vector(8, 8), self.vector(8.00000001, 8)
        for a, b, expected in ((ref, tied, "top1_tie"), (tied, ref, "top1_tie"),
                               (ref, close, "top1_mismatch")):
            row = compare_logits(a, b)
            self.assertTrue(row["numeric_passed"])
            self.assertFalse(row["passed"])
            self.assertEqual(row["review_reasons"], [expected])
            self.assertEqual(row["tied_winner"], expected == "top1_tie")
        self.assertGreater(compare_logits(ref, close)["reference_margin"], 0.)

    def test_extreme_logits_use_log_space(self):
        ref = self.vector(10000, -10000)
        row = compare_logits(ref, -ref, target_id=0)
        self.assertEqual(row["kl_ref_actual"], 20000.)
        self.assertEqual(row["total_variation"], 1.)
        self.assertEqual(row["logprob_delta"], -20000.)
        self.assertLess(row["cosine"], -0.999)
        json.dumps(row, allow_nan=False)

    def test_fp64_and_tiny_or_large_vectors(self):
        for magnitude in (1.e-200, 1.e200):
            ref = self.vector(magnitude, -magnitude, 0.)
            row = compare_logits(ref, ref, target_id=2)
            self.assertTrue(row["passed"])
            self.assertEqual(row["review_reasons"], [])
            self.assertEqual(row["relative_l2"], 0.)
            self.assertEqual(row["kl_ref_actual"], 0.)
            self.assertEqual(row["total_variation"], 0.)
            json.dumps(row, allow_nan=False)

    def test_reject_bad_ids_nonfinite_and_zero_norms(self):
        ref = self.vector(1., 2.)
        for invalid in (True, -1, 2, 1.0, "1"):
            with self.subTest(target=invalid), self.assertRaises(ValueError):
                compare_logits(ref, ref, target_id=invalid)
        for bad in (self.vector(0., 0.), self.vector(-math.inf, 0.), self.vector(math.nan, 0.)):
            for a, b in ((ref, bad), (bad, ref)):
                with self.assertRaises(ValueError):
                    compare_logits(a, b)
