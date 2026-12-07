"""Summarize saved official predictions at the frozen primary cutoffs."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.run.resolve()):
        parser.error("Choose an output directory outside the official run")
    if not (args.run / "COMPLETE").is_file():
        parser.error("Official run is incomplete")
    metadata = json.loads((args.run / "run_metadata.json").read_text(encoding="utf-8"))
    predictions = args.run / "predictions.csv"
    for path, expected in (
        (predictions, metadata["artifact_sha256"]["predictions.csv"]),
        (args.responses, metadata["dataset"]["sha256"]["response.jsonl"]),
    ):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {path.name}")
    data = pd.read_csv(predictions, dtype={"response_id": str, "source_id": str}, float_precision="round_trip")
    if len(data) != 875 or not data.response_id.is_unique or set(data.target) != {0, 1}:
        raise ValueError("Unexpected official predictions")
    thresholds = metadata["frozen_protocol"]["thresholds"]["0.05"]
    stat = float(thresholds["Statistical baseline"])
    align = float(thresholds["AlignScore-base nli_sp"])
    data["logistic_flag"] = (data.full_l2_C1 >= stat).astype(int)
    data["alignscore_flag"] = (data.hallucination_score >= align).astype(int)
    data["distance"] = (data.full_l2_C1 - stat).abs() + (data.hallucination_score - align).abs()
    ids = set(data.response_id)
    labels = {}
    source_ids = {}
    with args.responses.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["id"] in ids:
                if row["id"] in labels or row["split"] != "test" or row["quality"] != "good":
                    raise ValueError("Duplicate or ineligible archived response")
                labels[row["id"]] = row["labels"]
                source_ids[row["id"]] = row["source_id"]
    if (set(labels) != ids or not data.response_id.map(source_ids).eq(data.source_id).all()
            or not data.response_id.map(lambda key: int(bool(labels[key]))).eq(data.target).all()):
        raise ValueError("Archived IDs, sources or labels differ from pinned data")
    data["implicit_only"] = data.response_id.map(
        lambda key: bool(labels[key]) and all(label["implicit_true"] for label in labels[key])
    )
    group_keys = ["target", "logistic_flag", "alignscore_flag"]
    strata = data.groupby(group_keys, sort=True)
    counts = strata.size().rename("responses").reset_index()
    errors = data.loc[~(data.target.eq(data.logistic_flag) & data.target.eq(data.alignscore_flag))]
    cases = errors.sort_values(["distance", "response_id"]).groupby(group_keys, sort=True).head(1)
    positive_groups = data.loc[data.target == 1].groupby("implicit_only")
    annotation_counts = positive_groups.agg(
        positives=("target", "size"), logistic_detected=("logistic_flag", "sum"),
        alignscore_detected=("alignscore_flag", "sum"),
    ).reset_index()
    args.out.mkdir(parents=True, exist_ok=False)
    counts.to_csv(args.out / "error_strata.csv", index=False)
    cases.sort_values(group_keys)[group_keys + [
        "response_id", "source_id", "generator", "full_l2_C1", "hallucination_score", "distance"
    ]].to_csv(args.out / "error_cases.csv", index=False)
    annotation_counts.to_csv(args.out / "annotation_slices.csv", index=False)


if __name__ == "__main__":
    main()
