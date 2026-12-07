"""Run and resume the matched AlignScore development experiment."""

import argparse
from contextlib import closing
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sqlite3
from time import perf_counter

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import psutil
import torch

from phase2.alignscore_base import (
    ASSETS, ASSET_ROOT, CHECKPOINT_REVISION, IMPLEMENTATION_REVISION, MODE,
    PAIR_BATCH, PUNKT_REVISION, ROBERTA_REVISION, AlignScorer, fetch_asset, setup_assets, sha256,
)

PHASE1 = Path("results")
RESULTS = PHASE1 / "phase2"
DATA = Path("data")
DATASET_REVISION = "1d52a81c9e28e79e252a1945d858eb8dfd975c23"
DATASET_HASHES = {
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
}
SEED = 42


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    value.to_csv(temporary, index=False)
    temporary.replace(path)


def jsonl_file(name):
    with (DATA / name).open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def load_development():
    for name, checksum in DATASET_HASHES.items():
        source = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{DATASET_REVISION}/dataset/{name}"
        fetch_asset(DATA / name, source, checksum)
    oof = pd.read_csv(
        PHASE1 / "oof_predictions.csv", dtype={"response_id": str, "source_id": str},
        usecols=["response_id", "source_id", "fold", "target", "full_l2_C1"],
    )
    sources = {
        row["source_id"]: row["source_info"]["passages"]
        for row in jsonl_file("source_info.jsonl") if row["task_type"] == "QA"
    }
    records = [
        {"response_id": row["id"], "source_id": row["source_id"],
         "target": int(bool(row["labels"])), "answer": row["response"],
         "context": sources[row["source_id"]]}
        for row in jsonl_file("response.jsonl")
        if row["split"] == "train" and row["quality"] == "good" and row["source_id"] in sources
    ]
    texts = pd.DataFrame(records)
    if set(texts["response_id"]) != set(oof["response_id"]):
        raise ValueError("Phase 1 IDs differ from the official development cohort")
    cohort = oof.merge(texts, on=["response_id", "source_id", "target"], validate="one_to_one")
    if (len(cohort), cohort["source_id"].nunique(), int(cohort["target"].sum())) != (4892, 839, 1546):
        raise ValueError("Cohort mismatch in IDs, groups or strict labels")
    if not cohort.groupby("source_id")["fold"].nunique().eq(1).all() or set(cohort["fold"]) != set(range(1, 6)):
        raise ValueError("Invalid Phase 1 fold assignment")
    return cohort


def setup_device(device, threads):
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")


def provenance(device, threads, microbatch, amp):
    packages = ("torch", "transformers", "tokenizers", "nltk", "numpy", "pandas",
                "scikit-learn", "requests", "psutil", "matplotlib")
    return {
        "mode": MODE, "seed": SEED, "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_first_uploaded_utc": "2023-06-01T17:09:47Z",
        "implementation_revision": IMPLEMENTATION_REVISION,
        "roberta_revision": ROBERTA_REVISION, "punkt_revision": PUNKT_REVISION,
        "license": "MIT (checkpoint model card and upstream code)",
        "assets": {key: {"url": url, "sha256": digest} for key, (url, digest) in ASSETS.items()},
        "dataset_revision": DATASET_REVISION, "dataset_sha256": DATASET_HASHES,
        "phase1_OOF_sha256": sha256(PHASE1 / "oof_predictions.csv"),
        "phase1_latency_sha256": sha256(PHASE1 / "latency_samples.csv"),
        "source_sha256": {
            name: sha256(Path(__file__).parent / name)
            for name in ("alignscore_base.py", "run_alignscore.py")
        },
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "packages": {name: version(name) for name in packages},
        "device": device, "cpu_threads": threads, "tokenizer_batch": PAIR_BATCH,
        "inference_microbatch": microbatch, "mixed_precision": amp,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
    }


def run_block(scorer, block, microbatch, amp):
    start = perf_counter()
    prepared = [scorer.prepare(row.context, row.answer, audit=True) for row in block.itertuples()]
    scores = scorer.score_prepared(prepared, batch_size=microbatch, amp=amp)
    elapsed = perf_counter() - start
    rows = []
    for response_id, example, score in zip(block["response_id"], prepared, scores, strict=True):
        if not 0 <= score <= 1:
            raise ValueError(f"Invalid nli_sp consistency score for {response_id}: {score}")
        rows.append({
            "response_id": response_id, "consistency_score": score,
            "context_chunks": example.chunks, "answer_sentences": example.sentences,
            "pairs": len(example.inputs), "max_untruncated_tokens": example.max_untruncated_tokens,
            "truncated_pairs": example.truncated_pairs, "fallback_batches": example.fallback_batches,
            "truncated_claim_pairs": example.truncated_claim_pairs,
        })
    return rows, elapsed


def save_pilot(scorer, cohort, metadata, microbatch, amp):
    path = RESULTS / "runtime_pilot.json"
    if path.exists():
        pilot = json.loads(path.read_text(encoding="utf-8"))
        if pilot.get("configuration") == metadata:
            print("Using the verified runtime pilot for this configuration.", flush=True)
            return
    sample = cohort.sample(n=64, random_state=SEED)
    run_block(scorer, sample.iloc[:8], microbatch, amp)
    if scorer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(scorer.device)
    rows, elapsed = run_block(scorer, sample, microbatch, amp)
    if amp:
        reference, _ = run_block(scorer, sample, microbatch, False)
        max_diff = max(abs(a["consistency_score"] - b["consistency_score"]) for a, b in zip(rows, reference))
        if max_diff > 0.003:
            raise ValueError(f"CUDA FP16 pilot exceeds 0.003 absolute tolerance: {max_diff}")
    else:
        max_diff = None
    pilot = {
        "configuration": metadata, "responses": len(sample), "pairs": sum(row["pairs"] for row in rows),
        "elapsed_seconds": elapsed, "responses_per_second": len(sample) / elapsed,
        "projected_full_seconds": len(cohort) * elapsed / len(sample),
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(scorer.device) if scorer.device.type == "cuda" else None
        ),
        "fp16_vs_fp32_max_absolute_error": max_diff,
    }
    write_csv(RESULTS / "runtime_pilot_responses.csv", pd.DataFrame(rows))
    write_json(path, pilot)
    print({key: value for key, value in pilot.items() if key != "configuration"}, flush=True)


def infer(args, cohort, scorer, metadata):
    database = ASSET_ROOT / "development_scores.sqlite3"
    with closing(sqlite3.connect(database, timeout=30)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK (id=1), contents TEXT)")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS predictions "
            "(response_id TEXT PRIMARY KEY, result TEXT NOT NULL)"
        )
        input_config = json.dumps(metadata, sort_keys=True)
        with connection:
            connection.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (input_config,))
        if connection.execute("SELECT contents FROM config WHERE id=1").fetchone()[0] != input_config:
            raise ValueError(f"Resume configuration differs from {database}. Move the old database before a new run.")

        completed = {record[0] for record in connection.execute("SELECT response_id FROM predictions")}
        if not completed.issubset(set(cohort["response_id"])):
            raise ValueError("Existing resumable scores contain unexpected IDs")
        missing = cohort.loc[~cohort["response_id"].isin(completed)]
        print(f"Resuming with {len(completed)}/{len(cohort)} committed scores.", flush=True)
        elapsed = 0.0
        block_size = 64
        for start in range(0, len(missing), block_size):
            rows, duration = run_block(scorer, missing.iloc[start:start + block_size], args.microbatch, args.amp)
            with connection:
                connection.executemany(
                    "INSERT INTO predictions VALUES (?, ?)",
                    [(row["response_id"], json.dumps(row, allow_nan=False)) for row in rows],
                )
            elapsed += duration
            completed_count = len(completed) + start + len(rows)
            print(f"{completed_count}/{len(cohort)} committed ({duration:.2f}s for {len(rows)})", flush=True)
            if args.stop_after and completed_count >= args.stop_after:
                return

        scores = pd.DataFrame([
            json.loads(row[0]) for row in connection.execute("SELECT result FROM predictions")
        ])
    merged = cohort.drop(columns=["answer", "context"]).merge(scores, on="response_id", validate="one_to_one")
    if len(merged) != len(cohort):
        raise ValueError("Full-score export lacks part of the development cohort")
    merged["hallucination_score"] = 1.0 - merged["consistency_score"]
    write_csv(RESULTS / "development_predictions.csv", merged)
    write_json(RESULTS / "inference_metadata.json", {
        **metadata, "responses": len(merged), "run_start_existing_scores": len(completed),
        "new_score_seconds": elapsed,
    })


def benchmark_cpu(cohort, scorer, metadata):
    phase1 = pd.read_csv(PHASE1 / "latency_samples.csv", dtype={"response_id": str})
    if scorer.device.type != "cpu" or metadata["cpu_threads"] != 1:
        raise ValueError("Matched latency requires one CPU thread")
    by_id = cohort.set_index("response_id")
    sample = by_id.loc[phase1["response_id"]]
    for row in sample.iloc[:10].itertuples():
        scorer.score_text(row.context, row.answer)

    measurements = []
    for row in sample.itertuples():
        start = perf_counter()
        score = scorer.score_text(row.context, row.answer)
        latency_ms = (perf_counter() - start) * 1000
        measurements.append((row.Index, score, latency_ms))
        if len(measurements) % 20 == 0:
            print(f"CPU timings: {len(measurements)}/{len(phase1)}", flush=True)
    frame = pd.DataFrame(measurements, columns=["response_id", "consistency_score_cpu", "alignscore_ms"])
    hourly = phase1.rename(columns={"latency_ms": "phase1_ms"}).merge(frame, on="response_id", validate="one_to_one")
    if len(hourly) != len(phase1) or len(hourly) != 200:
        raise ValueError("CPU timing sample mismatch")
    write_csv(RESULTS / "cpu_latency_samples.csv", hourly)
    write_json(RESULTS / "cpu_latency_summary.json", {
        "configuration": metadata, "batch_size_responses": 1, "warmup_responses": 10,
        "scope": "In-memory context and response through sentence splitting, tokenization, encoder and aggregation.",
        "samples": len(hourly), "alignscore_median_ms": float(hourly["alignscore_ms"].median()),
        "alignscore_p95_ms": float(hourly["alignscore_ms"].quantile(0.95)),
        "phase1_median_ms": float(hourly["phase1_ms"].median()),
        "phase1_p95_ms": float(hourly["phase1_ms"].quantile(0.95)),
        "process_rss_bytes": psutil.Process().memory_info().rss,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["infer", "latency"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--microbatch", type=int, default=32)
    parser.add_argument("--amp", action="store_true", help="CUDA FP16 autocast after pilot FP32 parity")
    parser.add_argument("--stop-after", type=int, default=0, help="Commit inference blocks up to this global count, then exit")
    args = parser.parse_args()
    if args.step == "latency" and (args.device != "cpu" or args.threads != 1 or args.amp):
        parser.error("latency uses one CPU thread and FP32")
    if min(args.threads, args.microbatch) < 1 or args.stop_after < 0:
        parser.error("thread and microbatch counts must be positive and stop count nonnegative")
    if args.amp and torch.device(args.device).type != "cuda":
        parser.error("AMP is available on CUDA only")
    RESULTS.mkdir(parents=True, exist_ok=True)
    setup_device(args.device, args.threads)
    setup_assets()
    cohort = load_development()
    metadata = provenance(args.device, args.threads, args.microbatch, args.amp)
    scorer = AlignScorer(args.device)
    if args.step == "infer":
        save_pilot(scorer, cohort, metadata, args.microbatch, args.amp)
        infer(args, cohort, scorer, metadata)
    else:
        benchmark_cpu(cohort, scorer, metadata)


if __name__ == "__main__":
    main()

