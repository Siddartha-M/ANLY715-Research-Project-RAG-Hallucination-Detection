"""Validate and report the matched Phase 2 development experiment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    PrecisionRecallDisplay, RocCurveDisplay, average_precision_score,
    brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score,
    recall_score, roc_auc_score, roc_curve,
)

from phase2.run_alignscore import PHASE1, RESULTS, load_development, sha256, write_csv, write_json

SCORES = {
    "Statistical baseline": "full_l2_C1",
    "AlignScore-base nli_sp": "hallucination_score",
}
BUDGETS = (0.05, 0.10, 0.20, 0.30)


def scoring_metrics(labels, scores):
    observed, predicted = calibration_curve(labels, scores, n_bins=10, strategy="uniform")
    bins = np.searchsorted(np.linspace(0, 1, 11)[1:-1], scores)
    counts = np.bincount(bins, minlength=10)
    return {
        "auroc": roc_auc_score(labels, scores), "average_precision": average_precision_score(labels, scores),
        "raw_brier": brier_score_loss(labels, scores), "raw_log_loss": log_loss(labels, scores),
        "raw_ece_10_bins": np.average(abs(observed - predicted), weights=counts[counts > 0]),
    }


def at_budget(labels, scores, budget):
    rates, recalls, cutoffs = roc_curve(labels, scores, drop_intermediate=False)
    eligible = np.flatnonzero(rates <= budget)
    best = eligible[np.argmax(recalls[eligible])]
    cutoff = float(cutoffs[best])
    classified = scores >= cutoff
    tn, fp, fn, tp = confusion_matrix(labels, classified, labels=[0, 1]).ravel()
    np.testing.assert_allclose([fp / (tn + fp), tp / (tp + fn)], [rates[best], recalls[best]])
    if fp / (tn + fp) > budget:
        raise ValueError("Budget exceeded")
    return {
        "fpr_budget": budget, "observed_fpr": rates[best], "threshold": cutoff,
        "recall": recall_score(labels, classified), "precision": precision_score(labels, classified, zero_division=0),
        "f1": f1_score(labels, classified, zero_division=0), "specificity": tn / (tn + fp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def save_plot(figure, name):
    figure.tight_layout()
    figure.savefig(RESULTS / name, dpi=160)
    plt.close(figure)


def plots(predictions, operating_points, latency):
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(12, 5))
    labels = predictions["target"]
    for model, column in SCORES.items():
        RocCurveDisplay.from_predictions(labels, predictions[column], name=model, ax=roc_ax)
        PrecisionRecallDisplay.from_predictions(labels, predictions[column], name=model, ax=pr_ax)
    roc_ax.plot([0, 1], [0, 1], linestyle="--", color="0.65")
    pr_ax.axhline(labels.mean(), linestyle="--", color="0.65")
    roc_ax.set_title("Development ROC")
    pr_ax.set_title("Development precision–recall")
    save_plot(fig, "development_discrimination.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model, rows in operating_points.groupby("model", sort=False):
        ax.plot(100 * rows["fpr_budget"], 100 * rows["recall"], "o-", label=model)
    ax.set(xlabel="Development false positive rate budget (%)", ylabel="Recall (%)",
           xticks=[5, 10, 20, 30], title="Recall within each false positive rate budget")
    ax.grid(alpha=0.25)
    ax.legend()
    save_plot(fig, "development_operating_points.png")

    if latency is None:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model, column in zip(SCORES, ["phase1_ms", "alignscore_ms"], strict=True):
        series = np.sort(latency[column])
        ax.step(series, np.arange(1, len(series) + 1) / len(series), label=model, where="post")
    ax.set(xscale="log", xlabel="End-to-end latency per response (ms, log scale)",
           ylabel="Fraction of responses", title="Matched single-thread CPU latency")
    ax.grid(alpha=0.25)
    ax.legend()
    save_plot(fig, "cpu_latency.png")


def main():
    expected = load_development()
    keys = ["response_id", "source_id", "fold", "target"]
    predictions = pd.read_csv(
        RESULTS / "development_predictions.csv", dtype={"response_id": str, "source_id": str},
        float_precision="round_trip",
    )
    pd.testing.assert_frame_equal(predictions[keys], expected[keys])
    np.testing.assert_allclose(predictions["full_l2_C1"], expected["full_l2_C1"])
    np.testing.assert_array_equal(predictions["hallucination_score"], 1 - predictions["consistency_score"])
    assert predictions["consistency_score"].between(0, 1).all()
    assert (predictions["pairs"] == predictions["context_chunks"] * predictions["answer_sentences"]).all()
    assert predictions["truncated_pairs"].between(0, predictions["pairs"]).all()
    assert predictions["truncated_claim_pairs"].between(0, predictions["truncated_pairs"]).all()

    result_rows, fold_rows, operating_rows = [], [], []
    for model, column in SCORES.items():
        result_rows.append({"model": model, **scoring_metrics(predictions["target"], predictions[column])})
        for fold, subset in predictions.groupby("fold"):
            fold_rows.append({"model": model, "fold": int(fold), "responses": len(subset),
                              **scoring_metrics(subset["target"], subset[column])})
        operating_rows.extend(
            {"model": model, **at_budget(predictions["target"], predictions[column], budget)}
            for budget in BUDGETS
        )
    metrics = pd.DataFrame(result_rows)
    operating_points = pd.DataFrame(operating_rows)
    baseline_report = pd.read_csv(PHASE1 / "model_metrics.csv").set_index("model").loc["full_l2_C1"]
    np.testing.assert_allclose(metrics.loc[0, ["auroc", "average_precision"]].astype(float),
                              baseline_report[["AUROC", "Average Precision"]].astype(float), atol=1e-12)
    legacy_operating_points = pd.read_csv(PHASE1 / "recall_at_fpr.csv").query("model == 'full_l2_C1'")
    np.testing.assert_allclose(operating_points.iloc[:4][["observed_fpr", "recall"]],
                              legacy_operating_points[["FPR", "Recall"]])
    write_csv(RESULTS / "model_metrics.csv", metrics)
    write_csv(RESULTS / "fold_metrics.csv", pd.DataFrame(fold_rows))
    write_csv(RESULTS / "recall_at_fpr.csv", operating_points)

    latency = None
    cpu_validation = {"cpu_latency_status": "incomplete"}
    if (RESULTS / "cpu_latency_summary.json").exists():
        latency = pd.read_csv(RESULTS / "cpu_latency_samples.csv", dtype={"response_id": str})
        first_latency = pd.read_csv(PHASE1 / "latency_samples.csv", dtype={"response_id": str})
        latency_info = json.loads((RESULTS / 'cpu_latency_summary.json').read_text(encoding='utf-8'))
        first_latency = first_latency.iloc[:latency_info['samples']]
        pd.testing.assert_series_equal(latency["response_id"], first_latency["response_id"])
        np.testing.assert_allclose(latency["phase1_ms"], first_latency["latency_ms"])
        checked = latency.merge(predictions[["response_id", "consistency_score"]], on="response_id", validate="one_to_one")
        difference = abs(checked["consistency_score"] - checked["consistency_score_cpu"])
        if len(checked) != latency_info["samples"] or difference.max() > 0.003:
            raise ValueError(f"CPU and complete-run scores diverged: max difference {difference.max()}")
        if not latency[["phase1_ms", "alignscore_ms"]].gt(0).all().all():
            raise ValueError("Invalid CPU latency values")
        cpu_validation = {
            "cpu_latency_status": "complete",
            "responses_cpu_gpu_parity": len(checked),
            "maximum_cpu_gpu_absolute_difference": float(difference.max()),
            "mean_cpu_gpu_absolute_difference": float(difference.mean()),
        }

    audit = {
        "responses": len(predictions), "sources": predictions["source_id"].nunique(),
        "positives": int(predictions["target"].sum()), "total_pairs": int(predictions["pairs"].sum()),
        "truncated_pairs": int(predictions["truncated_pairs"].sum()),
        "responses_with_truncation": int(predictions["truncated_pairs"].gt(0).sum()),
        "fallback_batches": int(predictions["fallback_batches"].sum()),
        "responses_with_fallback": int(predictions["fallback_batches"].gt(0).sum()),
        "truncated_claim_pairs": int(predictions["truncated_claim_pairs"].sum()),
        "largest_untruncated_pair": int(predictions["max_untruncated_tokens"].max()),
        "context_chunks_median": float(predictions["context_chunks"].median()),
        "answer_sentences_median": float(predictions["answer_sentences"].median()),
        **cpu_validation,
        "predictions_sha256": sha256(RESULTS / "development_predictions.csv"),
        "evaluation_source_sha256": sha256(Path(__file__)),
    }
    write_json(RESULTS / "tokenization_and_validation.json", audit)
    plots(predictions, operating_points, latency)
    print(metrics.to_string(index=False))
    print(operating_points.to_string(index=False))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

