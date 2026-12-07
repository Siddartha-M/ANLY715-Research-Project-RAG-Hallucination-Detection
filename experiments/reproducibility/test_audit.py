"""Regression checks for artifact corruption and threshold edge cases."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit import ROOT, audit, operating_point, read_csv, validate_pairing


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = read_csv(ROOT / "results/oof_predictions.csv")
        cls.second = read_csv(ROOT / "results/phase2/development_predictions.csv")

    def test_archived_checkpoint(self):
        self.assertEqual(audit(ROOT)["status"], "passed")

    def test_row_order_does_not_affect_pairing(self):
        validate_pairing(self.first, self.second.iloc[::-1])

    def test_duplicate_and_missing_ids(self):
        duplicate = self.second.copy()
        duplicate.loc[1, "response_id"] = duplicate.loc[0, "response_id"]
        for changed in [duplicate, self.second.iloc[1:]]:
            with self.subTest(rows=len(changed)), self.assertRaises((ValueError, AssertionError)):
                validate_pairing(self.first, changed)

    def test_source_leakage(self):
        # Change both archives, so a pairing-only check would miss leakage.
        first, second = self.first.copy(), self.second.copy()
        for frame in (first, second):
            frame.loc[0, "fold"] = frame.loc[0, "fold"] % 5 + 1
        with self.assertRaisesRegex(ValueError, "spans validation folds"):
            validate_pairing(first, second)

    def test_nonfinite_or_reversed_scores(self):
        for value in [np.nan, np.inf, -0.1, 1.1, 0.5]:
            changed = self.second.copy()
            changed.loc[0, "hallucination_score"] = value
            with self.subTest(value=value), self.assertRaises((ValueError, AssertionError)):
                validate_pairing(self.first, changed)

    def test_changed_metric_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "results", root / "results")
            path = root / "results/phase2/model_metrics.csv"
            metrics = read_csv(path)
            metrics.loc[0, "auroc"] += 0.01
            metrics.to_csv(path, index=False)
            with self.assertRaises(AssertionError):
                audit(root)

    def test_threshold_ties_and_inclusive_comparison(self):
        # The highest cutoff attaining full recall is 0.8, not 0.7.
        result = operating_point([1, 1, 0, 0], [0.9, 0.8, 0.7, 0.6], 0.5)
        self.assertEqual(result["threshold"], 0.8)
        self.assertEqual(result["tp"], 2)
        self.assertEqual(result["fp"], 0)
        # A tied positive/negative pair must enter together; no feasible positives.
        result = operating_point([1, 0], [0.5, 0.5], 0.05)
        self.assertEqual(result["threshold"], np.inf)
        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["tn"], 1)


if __name__ == "__main__":
    unittest.main()
