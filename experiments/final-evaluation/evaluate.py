"""Approval-gated final evaluation for the frozen ANLY715 detectors."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve,
)
from threadpoolctl import threadpool_limits

from experiments.grouped_bootstrap.run import MODELS, bootstrap
from experiments.reproducibility.audit import BUDGETS, read_csv, require
from experiments.validation_inputs import paired_development
from phase1 import export_pipeline as phase1

PROTOCOL = HERE / "protocol.json"
RUN = HERE / "runs" / "official-t1"
DATASET_REVISION = "1d52a81c9e28e79e252a1945d858eb8dfd975c23"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frozen_inputs():
    protocol = read_json(PROTOCOL)
    for path, digest in protocol["frozen_source_sha256_lf"].items():
        require(normalized_hash(ROOT / path) == digest, f"Frozen input changed: {path}")
    dev, _ = paired_development(ROOT / "results")
    points = read_csv(ROOT / "results/phase2/recall_at_fpr.csv")
    cutoffs = {}
    for budget in BUDGETS:
        saved = points.loc[points.fpr_budget == budget].set_index("model").threshold.to_dict()
        frozen = {key: float(value) for key, value in protocol["thresholds"][f"{budget:.2f}"].items()}
        require(saved == frozen and set(frozen) == set(MODELS), f"Cutoff mismatch for {budget}")
        cutoffs[budget] = frozen
    return protocol, dev, cutoffs


def load_logistic(protocol):
    model_path = ROOT / "models/phase1/full_l2_C1.joblib"
    sidecar = read_json(model_path.with_suffix(".json"))
    require(phase1.sha256(model_path) == sidecar["model_sha256"] == protocol["logistic_sha256"],
            "Frozen pipeline checksum mismatch")
    for name, expected in sidecar["packages"].items():
        require(version(name) == expected, f"Frozen pipeline requires {name}=={expected}")
    functions, hashes = phase1.load_notebook_functions(sidecar["seed"])
    require(hashes == sidecar["recipe"]["source_sha256_by_cell"], "Feature recipe changed")
    pipeline = joblib.load(model_path)
    verification = phase1.verify_round_trip(pipeline, pipeline, sidecar["features_in_order"])
    require(verification == sidecar["reload_verification"], "Fitted state fingerprint changed")
    require(int(pipeline.named_steps["scaler"].n_samples_seen_) == 4892
            and pipeline.named_steps["classifier"].C == 1
            and pipeline.named_steps["classifier"].penalty == "l2",
            "Unexpected training size or logistic configuration")
    return pipeline, functions["extract_features"], sidecar


def load_held_out(dataset, dev):
    paths = {name: ROOT / "data" / name for name in dataset["sha256"]}
    for name, path in paths.items():
        require(phase1.sha256(path) == dataset["sha256"][name], f"Dataset checksum mismatch: {name}")
    sources = {}
    for row in phase1.jsonlines(paths["source_info.jsonl"]):
        key = row["source_id"]
        require(isinstance(key, str) and key and key not in sources, "Invalid or duplicate source ID")
        sources[key] = row
    selected = []
    seen = set()
    for row in phase1.jsonlines(paths["response.jsonl"]):
        key = row["id"]
        require(isinstance(key, str) and key and key not in seen, "Invalid or duplicate response ID")
        seen.add(key)
        if row["split"] != "test" or row["quality"] != "good":
            continue
        source = sources[row["source_id"]]
        if source["task_type"] != "QA":
            continue
        context = source["source_info"]["passages"]
        answer = row["response"]
        require(all(isinstance(value, str) and value.strip() for value in (context, answer, row["model"]))
                and isinstance(row["labels"], list), "Invalid eligible response fields")
        selected.append(dict(response_id=key, source_id=row["source_id"],
                             generator=row["model"], target=int(bool(row["labels"])),
                             answer=answer, context=context))
    frame = pd.DataFrame(selected)
    require(len(frame) == 875 and set(frame.target) == {0, 1}, "Held-out cohort differs from protocol")
    require(not set(frame.response_id) & set(dev.response_id)
            and not set(frame.source_id) & set(dev.source_id), "Official split overlaps development")
    return frame


def load_aligner(protocol):
    import nltk
    import torch
    from phase2 import alignscore_base, run_alignscore

    reference = read_json(ROOT / "results/phase2/inference_metadata.json")
    config = protocol["alignscore"]
    for name, expected in config.items():
        require(reference[name] == expected, f"Archived AlignScore configuration differs: {name}")
    for name, expected in reference["packages"].items():
        require(version(name) == expected, f"Frozen AlignScore run requires {name}=={expected}")
    for name, (_, digest) in alignscore_base.ASSETS.items():
        require(digest == reference["assets"][name]["sha256"]
                and phase1.sha256(alignscore_base.ASSET_ROOT / name) == digest,
                f"Frozen AlignScore asset differs: {name}")
    asset_root = alignscore_base.ASSET_ROOT
    punkt = asset_root / "nltk_data"
    with ZipFile(asset_root / "punkt_tab.zip") as archive:
        for filename in ("abbrev_types.txt", "collocations.tab", "ortho_context.tab", "sent_starters.txt"):
            relative = f"tokenizers/punkt_tab/english/{filename}"
            require((punkt / relative).read_bytes() == archive.read(f"punkt_tab/english/{filename}"), "Extracted Punkt differs")
    nltk.data.path.insert(0, str(punkt.resolve()))
    run_alignscore.setup_device(config["device"], config["cpu_threads"])
    require(torch.version.cuda == reference["cuda_version"], "CUDA build differs from development")
    scorer = alignscore_base.AlignScorer(config["device"])
    provenance = run_alignscore.provenance(config["device"], config["cpu_threads"],
                                          config["inference_microbatch"], config["mixed_precision"])
    return scorer, provenance, run_alignscore.run_block


def score(frame, pipeline, extract, scorer, run_block, config):
    features = frame.rename(columns={"answer": "response"}).apply(extract, axis=1, result_type="expand")
    require(features.columns.tolist() == pipeline.feature_names_in_.tolist()
            and np.isfinite(features.to_numpy()).all(), "Invalid statistical feature matrix")
    with threadpool_limits(limits=1):
        statistical = pipeline.predict_proba(features)[:, 1]
    rows = []
    for start in range(0, len(frame), 64):
        block = frame.iloc[start:start + 64]
        batch, _ = run_block(scorer, block, config["inference_microbatch"], config["mixed_precision"])
        rows.extend(batch)
        print(f"Scored {start + len(block)}/{len(frame)} aligned responses", flush=True)
    aligned = pd.DataFrame(rows)
    require(aligned.response_id.is_unique and set(aligned.response_id) == set(frame.response_id),
            "Missing, duplicated or unexpected AlignScore responses")
    predictions = frame.drop(columns=["answer", "context"]).assign(full_l2_C1=statistical)
    predictions = predictions.merge(aligned, on="response_id", validate="one_to_one")
    predictions["hallucination_score"] = 1.0 - predictions.consistency_score
    return predictions


def operating_metrics(y, scores, threshold):
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(
        y, scores >= threshold, labels=[0, 1]).ravel())
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn + tp) / (tn + fp + fn + tp),
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else np.nan,
                specificity=tn / (tn + fp) if tn + fp else np.nan,
                fpr=fp / (tn + fp) if tn + fp else np.nan,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)


def ranking(y, scores):
    if y.nunique() < 2:
        return dict(auroc=np.nan, average_precision=np.nan)
    return dict(auroc=roc_auc_score(y, scores), average_precision=average_precision_score(y, scores))


def write_report(predictions, cutoffs, out, metadata, started, replicates=2000):
    keys = ["response_id", "source_id", "generator", "target", *MODELS.values()]
    require(not predictions[keys].isna().any().any() and predictions.response_id.is_unique
            and set(predictions.target) == {0, 1}
            and all(predictions[key].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
                    for key in ("response_id", "source_id", "generator"))
            and predictions[list(MODELS.values())].apply(lambda col: col.between(0, 1)).all().all(),
            "Invalid paired predictions")
    overall, operators, subgroup = [], [], []
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11, 4.4))
    y = predictions.target
    for model, column in MODELS.items():
        scores = predictions[column]
        metrics = ranking(y, scores)
        overall.append(dict(model=model, responses=len(y), positives=int(y.sum()), **metrics))
        for budget, thresholds in cutoffs.items():
            threshold = thresholds[model]
            operators.append(dict(model=model, development_fpr_budget=budget, threshold=threshold,
                                  **operating_metrics(y, scores, threshold)))
        for generator, group in predictions.groupby("generator", sort=True):
            primary = operating_metrics(group.target, group[column], cutoffs[.05][model])
            subgroup.append(dict(model=model, generator=generator, responses=len(group),
                                 positives=int(group.target.sum()), sources=group.source_id.nunique(),
                                 prevalence=group.target.mean(), **ranking(group.target, group[column]),
                                 recall_at_primary_cutoff=primary["recall"], fpr_at_primary_cutoff=primary["fpr"]))
        fpr, tpr, _ = roc_curve(y, scores)
        precision, recall, _ = precision_recall_curve(y, scores)
        roc.plot(fpr, tpr, label=f"{model} ({metrics['auroc']:.3f})")
        pr.plot(recall, precision, label=f"{model} ({metrics['average_precision']:.3f})")
    roc.plot([0, 1], [0, 1], "--", color="gray")
    pr.axhline(y.mean(), ls="--", color="gray")
    roc.set(xlabel="False positive rate", ylabel="Recall", title="ROC (AUROC)")
    pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall (average precision)")
    for axis in (roc, pr):
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle(metadata["cohort_display_name"])
    fig.tight_layout()

    intervals = []
    bootstrap_meta = {}
    for budget, thresholds in cutoffs.items():
        summary, _, details = bootstrap(predictions, thresholds, replicates=replicates, seed=42)
        summary["metric"] = summary.metric.str.replace("_at_frozen_5pct_cutoff", "", regex=False)
        summary["development_fpr_budget"] = np.where(summary.metric.isin(["recall", "fpr"]), budget, np.nan)
        if budget != .05:
            summary = summary[summary.metric.isin(["recall", "fpr"])]
        intervals.append(summary)
        details["cutoff_policy"] = "Frozen development cutoffs at the indicated budget"
        bootstrap_meta[f"{budget:.2f}"] = details
    tables = dict(predictions=predictions, overall_metrics=pd.DataFrame(overall),
                  operating_points=pd.DataFrame(operators), bootstrap_intervals=pd.concat(intervals),
                  generator_metrics=pd.DataFrame(subgroup))
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    fig.savefig(out / "roc_pr.png", dpi=150)
    plt.close(fig)

    lines = ["# " + metadata["cohort_display_name"], "",
             "Budgets label development threshold selection. FPR below is observed on the evaluation cohort.",
             "Intervals are paired source-group percentile intervals conditional on the frozen detectors and cutoffs.",
             "", "| Model or paired difference | Metric | Development budget | Estimate | 95% CI |",
             "|---|---|---:|---:|---:|"]
    for row in tables["bootstrap_intervals"].itertuples():
        budget = "—" if pd.isna(row.development_fpr_budget) else f"{row.development_fpr_budget:.0%}"
        lines.append(f"| {row.model} | {row.metric} | {budget} | {row.estimate:.4f} | "
                     f"[{row.ci_lower:.4f}, {row.ci_upper:.4f}] |")
    lines.extend(["", "| Model | Development budget | Accuracy | Precision | Recall | Specificity | Observed FPR | F1 | TN | FP | FN | TP |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in tables["operating_points"].itertuples():
        lines.append(f"| {row.model} | {row.development_fpr_budget:.0%} | {row.accuracy:.4f} | "
                     f"{row.precision:.4f} | {row.recall:.4f} | {row.specificity:.4f} | {row.fpr:.4f} | "
                     f"{row.f1:.4f} | {row.tn} | {row.fp} | {row.fn} | {row.tp} |")
    (out / "manuscript_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    metadata.update(bootstrap=bootstrap_meta, responses=len(y), positives=int(y.sum()),
                    source_groups=int(predictions.source_id.nunique()),
                    completed_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=perf_counter() - started,
                    artifact_sha256={path.name: phase1.sha256(path) for path in sorted(out.iterdir())
                                     if path.is_file()})
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    (out / "COMPLETE").touch(exist_ok=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-held-out", action="store_true",
                        help="Use only after explicit approval to execute Task T1.")
    args = parser.parse_args()
    if not args.approved_held_out:
        parser.error("Task T1 requires explicit approval and --approved-held-out")
    require(Path.cwd() == ROOT, "Run from the repository root")
    require(not RUN.exists() and not RUN.is_symlink(), f"Run directory already exists: {RUN}")
    started = perf_counter()
    now = datetime.now(timezone.utc).isoformat()
    protocol, dev, cutoffs = frozen_inputs()
    pipeline, extract, sidecar = load_logistic(protocol)
    scorer, align_metadata, run_block = load_aligner(protocol)
    # Exclusive creation also prevents concurrent runs. A failed run is retained for review.
    RUN.mkdir(parents=True, exist_ok=False)
    (RUN / "STARTED").write_text(now + "\n", encoding="utf-8")
    frame = load_held_out(sidecar["dataset"], dev)
    predictions = score(frame, pipeline, extract, scorer, run_block, protocol["alignscore"])
    write_report(predictions, cutoffs, RUN, {
        "cohort_display_name": "Official RAGTruth QA held-out evaluation",
        "started_utc": now, "command": [sys.executable, *sys.argv], "frozen_protocol": protocol,
        "protocol_sha256": phase1.sha256(PROTOCOL), "evaluation_source_sha256": phase1.sha256(Path(__file__)),
        "dataset_revision": DATASET_REVISION, "dataset": sidecar["dataset"], "logistic": sidecar,
        "alignscore": align_metadata,
    }, started)


if __name__ == "__main__":
    main()
