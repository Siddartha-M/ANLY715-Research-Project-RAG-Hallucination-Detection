# V1: offline checkpoint audit

This independent check reads the saved Phase 1 and Phase 2 development CSVs.
It imports no inference code, downloads nothing, and does not modify the archived
results. It supports V1 in [TASKS.md](../../TASKS.md); it does not complete the
raw-data D1 audit or reproduce model training.

From the repository root on macOS/Linux (Python 3.11):

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r experiments/reproducibility/requirements.txt
.venv/bin/python experiments/reproducibility/audit.py --output experiments/reproducibility/audit_report.json
.venv/bin/python -m unittest discover -s experiments/reproducibility -v
.venv/bin/python -m pip check
```

On Windows, use `py -3.11 -m venv .venv` and replace `.venv/bin/python` with
`.venv\Scripts\python.exe`. In Colab, install the same requirements and use
`python` from the checkout root; Colab execution has not been verified.
An existing environment may be reused. Omitting `--output` prints JSON only.
Any failed check exits nonzero instead of writing a success report.

The audit verifies:

- Unique, nonmissing response IDs; exact paired source, label and fold fields;
  4,892 responses, 839 sources, 1,546 positives; folds 1–5; no source crossing folds.
- Finite scores in [0, 1], copied Phase 1 scores, and the consistency-to-hallucination transform.
- Both models' pooled and all ten per-fold AUROC/AP rows against saved Phase 2
  tables, and the selected baseline's pooled AUROC/AP against Phase 1.
- All eight Phase 2 operating points using independent enumeration of distinct
  cutoffs, `score >= threshold`, and the highest threshold among recall ties.
  This includes confusion counts and reconciliation of the selected baseline's
  Phase 1 thresholds, recall and observed FPR.

[audit_report.json](audit_report.json) records the successful macOS Python 3.11.14
run, package versions, the audit source checksum, and SHA-256 hashes of input
file bytes as read from this checkout. These hashes identify local inputs; they
are not a comparison against the original Windows verification manifest, and
line-ending conversion can change byte hashes. The recomputed pooled AUROC/AP
were 0.7970284072/0.6558294461 for the baseline and
0.7684184317/0.5062381651 for AlignScore, matching the archives within 1e-12.
All seven regression tests passed, including corrupt IDs, source leakage in
both archives, invalid scores, a changed saved metric, and tied cutoffs.

Scope limits: raw QA/quality/split filters and annotation semantics are not
independently established by matching prediction exports. Feature leakage,
fresh-kernel notebook execution, training, inference, calibration metrics,
latency and upstream parity are outside this audit. The held-out split remains
reserved. This result verifies archived ranking/operating-point consistency,
not full experimental reproduction or a new performance estimate.
