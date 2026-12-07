"""Verified inputs shared by the development-only validation reports."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments.reproducibility.audit import ROOT, audit, read_csv, require


def paired_development(results):
    """Run the merged audit and verify archived input bytes against PR #1."""
    results = Path(results).resolve()
    require(results.name == "results", "Expected the repository results/ directory")
    checked = audit(results.parent)
    manifest = json.loads((ROOT / "experiments/reproducibility/audit_report.json").read_text())
    for name, expected in manifest["sha256"].items():
        data = (results.parent / name).read_bytes()
        # Git may check out text files with CRLF on Windows.
        require(hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == expected,
                f"Archived input differs from PR #1: {name}")
    return read_csv(results / "phase2/development_predictions.csv"), checked


def generator_metadata(paired, response_file, expected_hash):
    raw = Path(response_file).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_hash, "RAGTruth checksum mismatch")
    ids = set(paired.response_id)
    rows = []
    for line in raw.splitlines():
        record = json.loads(line)
        if record["id"] in ids:
            require(record["split"] == "train" and record["quality"] == "good",
                    "Development metadata split or quality mismatch")
            rows.append((record["id"], record["source_id"], int(bool(record["labels"])), record["model"]))
    meta = pd.DataFrame(rows, columns=["response_id", "source_id", "target", "generator"])
    require(meta.response_id.is_unique and set(meta.response_id) == ids,
            "Missing or duplicate generator metadata IDs")
    joined = paired.merge(meta, on=["response_id", "source_id", "target"],
                          how="left", validate="one_to_one")
    generators = {"gpt-4-0613", "gpt-3.5-turbo-0613", "mistral-7B-instruct",
                  "llama-2-13b-chat", "llama-2-70b-chat", "llama-2-7b-chat"}
    require(joined.generator.notna().all() and set(joined.generator) == generators,
            "Source, label, or generator mismatch")
    return joined
