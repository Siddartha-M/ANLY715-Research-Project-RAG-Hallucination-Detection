"""Paired source-group bootstrap uncertainty for archived development scores."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.reproducibility.audit import ROOT, audit, read_csv, require

MODELS = {"Statistical baseline": "full_l2_C1", "AlignScore-base nli_sp": "hallucination_score"}
METRICS = ("auroc", "average_precision", "recall_at_frozen_5pct_cutoff", "fpr_at_frozen_5pct_cutoff")
DELTA = "Statistical baseline minus AlignScore-base nli_sp"


def draw_group_weights(group_codes, n_groups, rng):
    """Draw G groups, retaining every member and repeated-group multiplicity."""
    counts = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
    return counts[group_codes]


def metric_values(labels, scores, weights, threshold):
    positives = np.dot(weights, labels)
    negatives = np.dot(weights, 1 - labels)
    require(positives > 0 and negatives > 0, "Replicate needs both classes")
    classified = scores >= threshold
    return np.array([
        roc_auc_score(labels, scores, sample_weight=weights),
        average_precision_score(labels, scores, sample_weight=weights),
        np.dot(weights, classified & (labels == 1)) / positives,
        np.dot(weights, classified & (labels == 0)) / negatives,
    ])


def bootstrap(predictions, thresholds, replicates=2000, seed=42, confidence=0.95):
    require(replicates >= 2, "At least two replicate attempts are required")
    require(0 < confidence < 1, "Confidence must be between zero and one")
    columns = ["response_id", "source_id", "target", *MODELS.values()]
    require(not predictions[columns].isna().any().any(), "Missing prediction values")
    require(predictions.response_id.is_unique, "Duplicate response IDs")
    require(set(predictions.target) == {0, 1}, "Expected binary targets with both classes")
    require(np.isfinite(predictions[list(MODELS.values())]).all().all(), "Nonfinite scores")
    require(predictions[list(MODELS.values())].ge(0).all().all() and
            predictions[list(MODELS.values())].le(1).all().all(), "Scores outside [0, 1]")
    require(set(thresholds) == set(MODELS), "Missing model cutoffs")
    require(all(np.isfinite(t) or t == np.inf for t in thresholds.values()), "Invalid cutoff")
    # Canonical ordering makes the seeded output independent of CSV row order.
    predictions = predictions.sort_values("response_id").reset_index(drop=True)
    codes, groups = pd.factorize(predictions.source_id, sort=True)
    labels = predictions.target.to_numpy()
    scores = [predictions[column].to_numpy() for column in MODELS.values()]
    cutoffs = [thresholds[model] for model in MODELS]
    point = np.stack([metric_values(labels, score, np.ones(len(labels)), cutoff)
                      for score, cutoff in zip(scores, cutoffs, strict=True)])
    rng = np.random.default_rng(seed)
    draws, skipped = [], 0
    for attempt in range(replicates):
        weights = draw_group_weights(codes, len(groups), rng)
        if np.dot(weights, labels) == 0 or np.dot(weights, 1 - labels) == 0:
            skipped += 1
            continue
        # Both models use the exact same group multiplicities in every replicate.
        values = np.stack([metric_values(labels, score, weights, cutoff)
                           for score, cutoff in zip(scores, cutoffs, strict=True)])
        draws.append((attempt, values))
    require(len(draws) >= 2, "Fewer than two valid replicates; cannot estimate intervals")
    samples = np.stack([values for _, values in draws])
    all_samples = np.concatenate([samples, (samples[:, 0] - samples[:, 1])[:, None]], axis=1)
    all_points = np.vstack([point, point[0] - point[1]])
    tail = (1 - confidence) / 2
    bounds = np.quantile(all_samples, [tail, 1 - tail], axis=0, method="linear")
    names = [*MODELS, DELTA]
    summary, raw = [], []
    for model_index, model in enumerate(names):
        for metric_index, metric in enumerate(METRICS):
            summary.append({"model": model, "metric": metric,
                            "estimate": all_points[model_index, metric_index],
                            "ci_lower": bounds[0, model_index, metric_index],
                            "ci_upper": bounds[1, model_index, metric_index]})
        for draw_index, (attempt, _) in enumerate(draws):
            raw.append({"attempt": attempt, "model": model,
                        **dict(zip(METRICS, all_samples[draw_index, model_index], strict=True))})
    metadata = {"seed": seed, "confidence": confidence, "attempted_replicates": replicates,
                "valid_replicates": len(draws), "skipped_single_class_replicates": skipped,
                "responses": len(predictions), "source_groups": len(groups),
                "sampling": "G source_id groups with replacement; paired response multiplicity weights",
                "interval": "Two-sided percentile, NumPy linear quantiles",
                "cutoff_policy": "Archived development-selected 5% FPR cutoffs held fixed in every replicate",
                "thresholds": thresholds, "delta_direction": DELTA,
                "invalid_replicate_policy": "Skip single-class draws without replacement attempts; fail if fewer than two valid"}
    return pd.DataFrame(summary), pd.DataFrame(raw), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/grouped_bootstrap/results")
    args = parser.parse_args()
    require(not args.output_dir.resolve().is_relative_to((ROOT / "results").resolve()),
            "Keep bootstrap outputs outside archived results/")
    checked = audit(ROOT)  # Fail before estimating uncertainty on an inconsistent cohort.
    prediction_path = ROOT / "results/phase2/development_predictions.csv"
    threshold_path = ROOT / "results/phase2/recall_at_fpr.csv"
    points = read_csv(threshold_path)
    thresholds = points.loc[points.fpr_budget == 0.05].set_index("model").threshold.to_dict()
    summary, draws, metadata = bootstrap(read_csv(prediction_path), thresholds,
                                         args.replicates, args.seed, args.confidence)
    metadata.update({"command": [sys.executable, *sys.argv], "python": platform.python_version(),
                     "platform": platform.platform(), "packages": checked["packages"],
                     "sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in [prediction_path, threshold_path, Path(__file__)]},
                     "limitations": ["Development-only, conditional on saved scores and selected cutoffs.",
                                     "No model refitting or correction for development model selection.",
                                     "Frozen-cutoff FPR varies across resamples; 5% is not enforced anew.",
                                     "Raw dataset cohort/annotations have not been independently re-audited."]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "confidence_intervals.csv", index=False)
    draws.to_csv(args.output_dir / "replicates.csv", index=False)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Valid replicates: {metadata['valid_replicates']}/{args.replicates}")


if __name__ == "__main__":
    main()
