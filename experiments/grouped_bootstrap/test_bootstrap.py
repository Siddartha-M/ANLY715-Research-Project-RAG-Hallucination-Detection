import unittest

import numpy as np
import pandas as pd

from experiments.grouped_bootstrap.run import (
    DELTA, MODELS, bootstrap, draw_group_weights, metric_values,
)


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "response_id": ["a", "b", "c", "d", "e", "f"],
            "source_id": ["x", "x", "y", "y", "z", "z"],
            "target": [0, 1, 1, 0, 0, 1],
            "full_l2_C1": [0.1, 0.8, 0.7, 0.4, 0.3, 0.6],
            "hallucination_score": [0.1, 0.8, 0.7, 0.4, 0.3, 0.6],
        })
        self.cutoffs = dict.fromkeys(MODELS, 0.5)

    def test_group_multiplicity_matches_explicit_draw(self):
        codes = np.array([0, 0, 1, 1, 1, 2])
        selected = np.random.default_rng(42).integers(3, size=3)
        expanded = np.concatenate([np.flatnonzero(codes == group) for group in selected])
        weights = draw_group_weights(codes, 3, np.random.default_rng(42))
        np.testing.assert_array_equal(weights, np.bincount(expanded, minlength=6))

    def test_weighted_metrics_equal_expanded_rows_with_ties(self):
        labels = np.array([0, 1, 0, 1])
        scores = np.array([0.5, 0.5, 0.2, 0.8])
        weights = np.array([2, 2, 0, 1])
        indices = np.repeat(np.arange(4), weights)
        np.testing.assert_allclose(metric_values(labels, scores, weights, 0.5),
                                   metric_values(labels[indices], scores[indices], np.ones(5), 0.5))

    def test_identical_models_have_zero_paired_difference(self):
        summary, draws, _ = bootstrap(self.frame, self.cutoffs, replicates=20)
        delta = summary[summary.model == DELTA]
        np.testing.assert_array_equal(delta[["estimate", "ci_lower", "ci_upper"]], np.zeros((4, 3)))
        self.assertEqual(len(draws), 60)

    def test_seeded_results_ignore_input_row_order(self):
        first = bootstrap(self.frame, self.cutoffs, replicates=20)
        second = bootstrap(self.frame.iloc[::-1], self.cutoffs, replicates=20)
        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])
        self.assertEqual(first[2], second[2])

    def test_single_class_replicates_are_counted_and_skipped(self):
        frame = self.frame.iloc[:2].copy()
        frame["source_id"] = ["negative", "positive"]
        _, _, metadata = bootstrap(frame, self.cutoffs, replicates=100)
        self.assertGreater(metadata["skipped_single_class_replicates"], 0)
        self.assertEqual(metadata["valid_replicates"] + metadata["skipped_single_class_replicates"], 100)
        with self.assertRaisesRegex(ValueError, "Fewer than two valid"):
            bootstrap(frame, self.cutoffs, replicates=2, seed=0)

    def test_invalid_inputs_fail(self):
        for arguments in [{"replicates": 1}, {"confidence": 1}, {"confidence": 0}]:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                bootstrap(self.frame, self.cutoffs, **arguments)
        changed = self.frame.copy()
        changed.loc[0, "full_l2_C1"] = np.inf
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            bootstrap(changed, self.cutoffs)


if __name__ == "__main__":
    unittest.main()
