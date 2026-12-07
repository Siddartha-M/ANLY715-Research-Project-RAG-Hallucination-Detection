"""Synthetic and archived-development checks. This suite never loads test rows."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

script = Path(__file__).with_name("evaluate.py")
spec = importlib.util.spec_from_file_location("final_evaluation", script)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class ReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.dev, cls.cutoffs = evaluation.frozen_inputs()

    def test_confusion_and_inclusive_threshold(self):
        actual = evaluation.operating_metrics([1, 0, 1, 0], np.array([.5, .5, .4, .1]), .5)
        self.assertEqual(tuple(actual[key] for key in ("tn", "fp", "fn", "tp")), (1, 1, 1, 1))
        self.assertEqual([actual[key] for key in ("accuracy", "precision", "recall", "specificity", "fpr", "f1")],
                         [.5] * 6)
        self.assertTrue(np.isnan(evaluation.ranking(pd.Series([1, 1]), [.3, .4])["auroc"]))

    def test_export_and_paired_intervals(self):
        data = self.dev.assign(generator="synthetic subgroup")
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            evaluation.write_report(data, self.cutoffs, out, {"cohort_display_name": "Development test fixture"},
                                    perf_counter())
            observed = pd.read_csv(out / "bootstrap_intervals.csv")
            primary = observed.loc[observed.development_fpr_budget.isna()
                                   | observed.development_fpr_budget.eq(.05)].drop(columns="development_fpr_budget")
            primary["metric"] = primary.metric.replace({"recall": "recall_at_frozen_5pct_cutoff",
                                                         "fpr": "fpr_at_frozen_5pct_cutoff"})
            reference = pd.read_csv(evaluation.ROOT / "experiments/grouped_bootstrap/results/confidence_intervals.csv")
            pd.testing.assert_frame_equal(primary.reset_index(drop=True), reference, atol=1e-12, rtol=0)
            self.assertEqual(len(observed), 30)
            self.assertEqual(len(pd.read_csv(out / "predictions.csv")), 4892)
            self.assertTrue((out / "COMPLETE").is_file())
            self.assertEqual(len(evaluation.read_json(out / "run_metadata.json")["artifact_sha256"]), 7)

    def test_reject_duplicate_response_ids(self):
        with TemporaryDirectory() as tmp:
            duplicate = pd.concat([self.dev, self.dev.iloc[:1]]).assign(generator="synthetic")
            with self.assertRaisesRegex(ValueError, "Invalid paired predictions"):
                evaluation.write_report(duplicate, self.cutoffs, Path(tmp), {}, perf_counter())

    def test_synthetic_split_and_strict_label(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            source = dict(source_id="s", task_type="QA", source_info={"passages": "Synthetic evidence."})
            (root / "data/source_info.jsonl").write_text(json.dumps(source), encoding="utf-8")
            rows = [dict(id=str(i), source_id="s", split="test", quality="good", model="synthetic",
                         response="Synthetic answer.", labels=[{"implicit_true": True}] if i else [])
                    for i in range(875)]
            rows.append(dict(rows[0], id="train-example", split="train"))
            (root / "data/response.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            dataset = {"sha256": {path.name: evaluation.phase1.sha256(path)
                                  for path in (root / "data").iterdir()}}
            with patch.object(evaluation, "ROOT", root):
                frame = evaluation.load_held_out(dataset, pd.DataFrame(
                    {"response_id": ["other"], "source_id": ["other"]}))
                self.assertEqual((len(frame), frame.target.sum()), (875, 874))
                with self.assertRaisesRegex(ValueError, "overlaps development"):
                    evaluation.load_held_out(dataset, pd.DataFrame(
                        {"response_id": ["other"], "source_id": ["s"]}))

    def test_pipeline_load_and_synthetic_scoring_join(self):
        pipeline, extract, _ = evaluation.load_logistic(self.protocol)
        frame = pd.DataFrame([
            dict(response_id="synthetic-a", source_id="source-a", target=0, generator="fixture",
                 answer="Paris is in France.", context="Paris is in France."),
            dict(response_id="synthetic-b", source_id="source-b", target=1, generator="fixture",
                 answer="Paris is in Germany.", context="Paris is in France."),
        ])

        def reversed_scores(scorer, block, microbatch, amp):
            return [{"response_id": key, "consistency_score": value}
                    for key, value in zip(reversed(block.response_id), [.2, .9], strict=True)], 0

        result = evaluation.score(frame, pipeline, extract, None, reversed_scores, self.protocol["alignscore"])
        np.testing.assert_allclose(result.hallucination_score, [.1, .8])
        self.assertTrue(result.full_l2_C1.between(0, 1).all())
        self.assertTrue(set(result.columns).isdisjoint({"context", "answer"}))


if __name__ == "__main__":
    unittest.main()
