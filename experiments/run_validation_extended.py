"""Supplementary retuning, fold summaries, generator slices and discrimination curves."""
import sys
import argparse
import json
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from experiments.reproducibility.audit import MODELS, operating_point, read_csv
from experiments.validation_inputs import generator_metadata, paired_development


def retuned_intervals(paired):
    labels = paired.target.to_numpy()
    scores = [paired[col].to_numpy() for col in MODELS.values()]
    budgets = (.05, .10)
    def recalls(indices):
        result = np.array([[operating_point(labels[indices], score[indices], budget)["recall"]
                            for budget in budgets] for score in scores])
        return np.vstack([result, result[0] - result[1]])

    point = recalls(np.arange(len(labels)))
    blocks = list(paired.groupby("source_id", sort=True).indices.values())
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        indices = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        if np.unique(labels[indices]).size == 2:
            draws.append(recalls(indices))
    lower, upper = np.quantile(draws, [.025, .975], axis=0)
    rows = [(model, budget, point[i,j], lower[i,j], upper[i,j], len(draws))
            for i, model in enumerate([*MODELS, "Statistical minus AlignScore"])
            for j, budget in enumerate(budgets)]
    return pd.DataFrame(rows, columns=["model","fpr_budget","estimate","ci_lower","ci_upper","valid_draws"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("responses", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.results.resolve()):
        parser.error("Write derived outputs outside the archived results directory")
    paired, _ = paired_development(args.results)
    dataset = json.loads((args.results / "run_metadata.json").read_text())["dataset"]
    data = generator_metadata(paired, args.responses, dataset["sha256"]["response.jsonl"])
    for folder in ["cross-validation","robustness","figures","grouped-bootstrap"]:
        (args.out / folder).mkdir(parents=True, exist_ok=True)

    folds = read_csv(args.results / "phase2/fold_metrics.csv")
    spread = folds.melt(id_vars="model", value_vars=["auroc", "average_precision"],
                        var_name="metric").groupby(["model","metric"]).value.agg(["mean","std","min","max"])
    spread.rename(columns={"std":"sd"}).to_csv(args.out / "cross-validation/V_cv_fold_spread.csv")
    retuned_intervals(paired).to_csv(args.out / "grouped-bootstrap/V_recall_at_fpr_CIs.csv", index=False)

    rows = []
    for generator, group in data.groupby("generator"):
        metrics = []
        for column in MODELS.values():
            metrics.extend([roc_auc_score(group.target, group[column]),
                            average_precision_score(group.target, group[column])])
        rows.append([generator,len(group),group.target.sum(),group.target.mean(),*metrics])
    pd.DataFrame(rows, columns=["generator","n","positives","prevalence","stat_auroc","stat_ap",
                                "align_auroc","align_ap"]).to_csv(args.out / "robustness/V3_subgroups_by_generator.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, column in MODELS.items():
        fpr, recall, _ = roc_curve(data.target, data[column])
        precision, sensitivity, _ = precision_recall_curve(data.target, data[column])
        axes[0].plot(fpr, recall, label=f"{name} ({roc_auc_score(data.target, data[column]):.3f})")
        axes[1].plot(sensitivity, precision, label=f"{name} ({average_precision_score(data.target, data[column]):.3f})")
    axes[0].plot([0,1],[0,1], '--', color='gray')
    axes[1].axhline(data.target.mean(), ls='--', color='gray')
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="ROC (AUROC)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall (average precision)")
    for axis in axes:
        axis.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Development cohort ({len(data):,} responses)")
    fig.tight_layout()
    fig.savefig(args.out / "figures/roc_pr_overlay.png", dpi=150)
    plt.close(fig)
    print(f"Verified metadata for {len(data)} development IDs across {len(rows)} generators.")


if __name__ == "__main__":
    main()
