"""Measure matched one-thread CPU latency with durable per-response timing."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import pandas as pd
import psutil

from phase2.run_alignscore import (
    ASSET_ROOT, PHASE1, RESULTS, AlignScorer, load_development, provenance,
    setup_assets, setup_device, sha256, write_csv, write_json,
)

DEFAULT_SAMPLES = 48
WARMUPS = 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    args = parser.parse_args()
    phase1 = pd.read_csv(PHASE1 / "latency_samples.csv", dtype={"response_id": str})
    if not WARMUPS <= args.samples <= len(phase1):
        parser.error(f"Select between {WARMUPS} and {len(phase1)} matched responses")
    matched = phase1.iloc[:args.samples].rename(columns={"latency_ms": "phase1_ms"})
    RESULTS.mkdir(parents=True, exist_ok=True)
    setup_device("cpu", 1)
    setup_assets()
    cohort = load_development().set_index("response_id")
    config = provenance("cpu", 1, 32, False)
    config["timing_source_sha256"] = sha256(Path(__file__))
    config["timing_ids"] = matched["response_id"].tolist()
    config["warmups"] = WARMUPS
    serialized = json.dumps(config, sort_keys=True)

    database = ASSET_ROOT / f"cpu_latency_{args.samples}.sqlite3"
    with closing(sqlite3.connect(database, timeout=30)) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, contents TEXT)")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS timing "
            "(response_id TEXT PRIMARY KEY, score REAL NOT NULL, latency_ms REAL NOT NULL)"
        )
        with connection:
            connection.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (serialized,))
        if connection.execute("SELECT contents FROM config WHERE id=1").fetchone()[0] != serialized:
            raise ValueError(f"Timing configuration changed. Archive {database} before restarting.")

        timed = {row[0] for row in connection.execute("SELECT response_id FROM timing")}
        print(f"CPU timing: {len(timed)}/{len(matched)} responses already saved.", flush=True)
        pending = [response_id for response_id in config["timing_ids"] if response_id not in timed]
        if pending:
            scorer = AlignScorer("cpu")
            sample = cohort.loc[config["timing_ids"], ["context", "answer"]]
            if not timed:
                for index, row in enumerate(sample.iloc[:WARMUPS].itertuples(), 1):
                    scorer.score_text(row.context, row.answer)
                    print(f"CPU warmup {index}/{WARMUPS}", flush=True)
            else:
                # Rewarm the backend after a restart while retaining committed timings.
                row = sample.iloc[0]
                scorer.score_text(row["context"], row["answer"])
            for index, row in enumerate(sample.loc[pending].itertuples(), len(timed) + 1):
                start = perf_counter()
                score = scorer.score_text(row.context, row.answer)
                latency_ms = (perf_counter() - start) * 1000
                if not 0 <= score <= 1 or latency_ms <= 0:
                    raise ValueError(f"Invalid latency measurement for response {row.Index}")
                with connection:
                    connection.execute("INSERT INTO timing VALUES (?, ?, ?)", (row.Index, score, latency_ms))
                print(f"CPU timing {index}/{len(matched)}: {latency_ms:.2f} ms", flush=True)
        measurements = pd.read_sql_query("SELECT * FROM timing", connection)

    latency = matched.merge(
        measurements.rename(columns={"score": "consistency_score_cpu", "latency_ms": "alignscore_ms"}),
        on="response_id", validate="one_to_one",
    )
    if len(latency) != len(matched):
        raise ValueError("Incomplete matched CPU sample")
    write_csv(RESULTS / "cpu_latency_samples.csv", latency)
    write_json(RESULTS / "cpu_latency_summary.json", {
        "configuration": config, "batch_size_responses": 1, "warmup_responses": WARMUPS,
        "selection": "Prefix of the original seeded Phase 1 latency sample order",
        "scope": "In-memory context and response through sentence splitting, tokenization, encoder and aggregation.",
        "samples": len(latency), "resumed_rows": len(timed),
        "alignscore_median_ms": float(latency["alignscore_ms"].median()),
        "alignscore_p95_ms": float(latency["alignscore_ms"].quantile(0.95)),
        "phase1_median_ms": float(latency["phase1_ms"].median()),
        "phase1_p95_ms": float(latency["phase1_ms"].quantile(0.95)),
        "process_rss_bytes": psutil.Process().memory_info().rss,
    })
    print("Matched CPU timings and summary saved.", flush=True)


if __name__ == "__main__":
    main()

