"""Reproduce development metrics, primary uncertainty and matched CPU timing."""
import sys
import argparse
import hashlib
import json
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from experiments.grouped_bootstrap.run import bootstrap
from experiments.reproducibility.audit import ROOT, read_csv, require
from experiments.validation_inputs import paired_development


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=ROOT / "results")
    parser.add_argument("out", nargs="?", type=Path, default=ROOT / "experiments")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.results.resolve()):
        parser.error("Write derived outputs outside the archived results directory")
    paired, checked = paired_development(args.results)
    phase2 = args.results / "phase2"
    points = read_csv(phase2 / "recall_at_fpr.csv")
    thresholds = points[points.fpr_budget == .05].set_index("model").threshold.to_dict()
    summary, _, _ = bootstrap(paired, thresholds)
    reference = read_csv(ROOT / "experiments/grouped_bootstrap/results/confidence_intervals.csv")
    pd.testing.assert_frame_equal(summary, reference, atol=1e-12, rtol=0)

    pooled = read_csv(phase2 / "model_metrics.csv").set_index("model")
    reproduction = []
    for row in checked["ranking_metrics"]:
        for metric in ("auroc", "average_precision"):
            archived = pooled.loc[row["model"], metric]
            reproduction.append((row["model"], metric, archived, row[metric], abs(archived-row[metric])))

    archive = json.loads((phase2 / "verification.json").read_text())["phase2_artifact_sha256"]
    for filename in ("cpu_latency_samples.csv", "cpu_latency_summary.json"):
        data = (phase2 / filename).read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()
        require(digest == archive[filename], f"Timing archive checksum mismatch: {filename}")
    latency = read_csv(phase2 / "cpu_latency_samples.csv")
    timing = json.loads((phase2 / "cpu_latency_summary.json").read_text())
    expected_ids = read_csv(args.results / "latency_samples.csv").iloc[:timing["samples"]]
    require(latency.response_id.tolist() == expected_ids.response_id.tolist()
            and latency.response_id.is_unique and set(latency.response_id) <= set(paired.response_id),
            "Invalid matched latency sample")
    np.testing.assert_allclose(latency.phase1_ms, expected_ids.latency_ms, rtol=0, atol=1e-12)
    times = latency[["phase1_ms", "alignscore_ms"]]
    require(np.isfinite(times).all().all() and times.gt(0).all().all(), "Invalid timings")
    np.testing.assert_allclose(times.median(), [timing["phase1_median_ms"], timing["alignscore_median_ms"]])
    efficiency = times.describe(percentiles=[.25,.5,.75]).T
    efficiency = efficiency.rename(columns={"count":"n","50%":"median_ms","mean":"mean_ms",
                                             "25%":"p25_ms","75%":"p75_ms"})
    efficiency["n"] = efficiency["n"].astype(int)
    efficiency.index = pd.Index(["Statistical (phase1)", "AlignScore-base"], name="detector")
    speedup = latency.alignscore_ms.median() / latency.phase1_ms.median()

    for folder in ["reproducibility", "grouped-bootstrap", "efficiency"]:
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(reproduction, columns=["model","metric","reported","recomputed","abs_diff"]).to_csv(
        args.out / "reproducibility/V1_reproduction.csv", index=False)
    summary.to_csv(args.out / "grouped-bootstrap/V2_grouped_bootstrap_CIs.csv", index=False)
    efficiency[["n","median_ms","mean_ms","p25_ms","p75_ms"]].to_csv(args.out / "efficiency/E1_efficiency.csv")
    (args.out / "efficiency/E1_speedup.json").write_text(
        json.dumps({"median_speedup_x": speedup, "matched_n": len(times)}, indent=2) + "\n")
    print(f"Verified {len(summary)} primary interval rows against PR #1; {len(times)} matched timings.")


if __name__ == "__main__":
    main()
