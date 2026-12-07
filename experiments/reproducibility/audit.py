"""Offline V1 audit of archived development predictions; no model/data downloads."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["response_id", "source_id", "fold", "target"]
MODELS = {
    "Statistical baseline": "full_l2_C1",
    "AlignScore-base nli_sp": "hallucination_score",
}
BUDGETS = (0.05, 0.10, 0.20, 0.30)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    return pd.read_csv(path, dtype={"response_id": str, "source_id": str},
                       float_precision="round_trip")


def validate_pairing(first, second):
    """Validate keys before aligning by ID, allowing harmless row reordering."""
    for name, frame in (("Phase 1", first), ("Phase 2", second)):
        require(not frame[KEYS].isna().any().any(), f"{name}: missing keys")
        require(frame.response_id.is_unique, f"{name}: duplicate response_id")
        require(frame.target.isin([0, 1]).all(), f"{name}: invalid target")
        require(set(frame.fold) == {1, 2, 3, 4, 5}, f"{name}: invalid folds")
        require(frame.groupby("source_id").fold.nunique().eq(1).all(),
                f"{name}: source_id spans validation folds")
    first = first.sort_values("response_id").reset_index(drop=True)
    second = second.sort_values("response_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(first[KEYS], second[KEYS])
    np.testing.assert_allclose(first.full_l2_C1, second.full_l2_C1, rtol=0, atol=1e-12)
    for column in ["full_l2_C1", "consistency_score", "hallucination_score"]:
        require(np.isfinite(second[column]).all() and second[column].between(0, 1).all(),
                f"Invalid score: {column}")
    np.testing.assert_allclose(second.hallucination_score, 1 - second.consistency_score,
                               rtol=0, atol=1e-15)
    return first, second


def operating_point(labels, scores, budget):
    """Enumerate all distinct cutoffs, including +inf; keep highest recall tie."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    tp = np.r_[0, np.cumsum(sorted_labels)[ends]]
    fp = np.r_[0, np.cumsum(1 - sorted_labels)[ends]]
    thresholds = np.r_[np.inf, sorted_scores[ends]]
    positives, negatives = labels.sum(), (1 - labels).sum()
    eligible = np.flatnonzero(fp / negatives <= budget)
    best = eligible[np.argmax(tp[eligible])]
    tn, fp, fn, tp = int(negatives - fp[best]), int(fp[best]), int(positives - tp[best]), int(tp[best])
    return {"threshold": float(thresholds[best]), "observed_fpr": fp / negatives,
            "recall": tp / positives, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn), "specificity": tn / negatives,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def compare(actual, saved, columns):
    for column in columns:
        np.testing.assert_allclose(actual[column], saved[column], rtol=0, atol=1e-12,
                                   err_msg=f"Archived metric differs: {column}")


def audit(root):
    paths = ["results/oof_predictions.csv", "results/phase2/development_predictions.csv",
             "results/run_metadata.json", "results/model_metrics.csv",
             "results/phase2/model_metrics.csv", "results/phase2/fold_metrics.csv",
             "results/recall_at_fpr.csv", "results/phase2/recall_at_fpr.csv"]
    first, paired = validate_pairing(read_csv(root / paths[0]), read_csv(root / paths[1]))
    cohort = {"development_responses": len(first), "development_sources": first.source_id.nunique(),
              "development_positives": int(first.target.sum())}
    metadata = json.loads((root / paths[2]).read_text())
    for key, expected in zip(cohort, (4892, 839, 1546), strict=True):
        require(cohort[key] == expected == metadata["cohort"][key], f"Cohort mismatch: {key}")
    pooled = read_csv(root / paths[4]).set_index("model")
    folds = read_csv(root / paths[5]).set_index(["model", "fold"])
    points = read_csv(root / paths[7]).set_index(["model", "fpr_budget"])
    legacy = read_csv(root / paths[6]).set_index(["model", "FPR budget"])
    require(pooled.index.is_unique and set(pooled.index) == set(MODELS), "Invalid pooled model rows")
    require(folds.index.is_unique and set(folds.index) == {(m, f) for m in MODELS for f in range(1, 6)},
            "Invalid fold metric rows")
    require(points.index.is_unique and set(points.index) == {(m, b) for m in MODELS for b in BUDGETS},
            "Invalid operating point rows")
    computed = []
    for model, column in MODELS.items():
        for fold, subset in [(None, paired), *paired.groupby("fold")]:
            actual = {"auroc": roc_auc_score(subset.target, subset[column]),
                      "average_precision": average_precision_score(subset.target, subset[column])}
            saved = pooled.loc[model] if fold is None else folds.loc[(model, fold)]
            compare(actual, saved, actual)
            if fold is None:
                computed.append({"model": model, **actual})
            else:
                require(saved.responses == len(subset), "Fold response count mismatch")
        for budget in BUDGETS:
            actual = operating_point(paired.target, paired[column], budget)
            compare(actual, points.loc[(model, budget)], actual)
            if model == "Statistical baseline":
                saved = legacy.loc[("full_l2_C1", budget)]
                compare(actual, {"threshold": saved.threshold, "recall": saved.Recall,
                                 "observed_fpr": saved.FPR}, ["threshold", "recall", "observed_fpr"])
    baseline = read_csv(root / paths[3]).set_index("model").loc["full_l2_C1"]
    compare(computed[0], {"auroc": baseline.AUROC, "average_precision": baseline["Average Precision"]},
            ["auroc", "average_precision"])
    return {"status": "passed", "scope": "Archived development predictions only",
            "cohort": cohort, "ranking_metrics": computed, "fold_metric_rows_checked": len(folds),
            "operating_points_checked": len(points),
            "limitations": ["Does not independently verify raw dataset filters or annotations.",
                            "Does not rerun feature extraction, model fitting, inference or timing.",
                            "Does not audit calibration metrics or held-out performance."],
            "python": platform.python_version(), "platform": platform.platform(),
            "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl"]},
            "sha256": {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="Optional audit JSON; archives are never overwritten")
    args = parser.parse_args()
    if args.output:
        require(args.output.resolve() != Path(__file__).resolve() and
                not args.output.resolve().is_relative_to((args.root / "results").resolve()),
                "Write audit output outside archived results/ and the audit source")
    report = json.dumps(audit(args.root), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
