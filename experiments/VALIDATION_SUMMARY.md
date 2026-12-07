# Reproducing the development validation

Run from the repository root with Python 3.11. The scripts read archived predictions and timings; they do not train models, run new inference or evaluate held-out responses.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r experiments/reproducibility/requirements.txt matplotlib==3.10.3
mkdir -p data
curl -fL https://raw.githubusercontent.com/ParticleMedia/RAGTruth/1d52a81c9e28e79e252a1945d858eb8dfd975c23/dataset/response.jsonl -o data/response.jsonl
.venv/bin/python -m experiments.run_validation results experiments
.venv/bin/python -m experiments.run_validation_extended results data/response.jsonl experiments
.venv/bin/python -m unittest discover -s experiments/reproducibility
.venv/bin/python -m unittest discover -s experiments/grouped_bootstrap
.venv/bin/python -m unittest experiments.test_validation_metadata
```

The last positional argument to either validation script is the output root. Use a new directory to compare a clean run with the committed artifacts. On Windows use the environment’s Scripts/python.exe. Only the macOS run was verified for this revision.

## Input verification

Both commands run the [merged offline audit](reproducibility/audit.py) before analysis. It validates the two score archives, exact IDs, source IDs, labels, folds, score direction, finite scores, source-group isolation, saved metrics and operating points. The scripts verify all eight audit input hashes against [PR #1’s manifest](reproducibility/audit_report.json) with LF line endings. CPU timing files are checked against the original [Windows archive hashes](../results/phase2/verification.json) with CRLF line endings. Timing IDs are matched in order to the Phase 1 sample and all 48 must belong to development.

The extended script checks the raw response file’s SHA-256 against the pinned [dataset metadata](../results/run_metadata.json): `e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073`. Every paired development ID must match exactly one generator record with the same source and strict label, training split and good quality. Scores never use the generator as a predictor. This verifies metadata for archived development IDs; it is not an independent reconstruction of the entire raw QA cohort.

## Evidence and interpretation

- [Observed versus archived ranking metrics](reproducibility/V1_reproduction.csv). The shared audit also reconciles all eight archived operating points, including highest-cutoff recall ties.
- [Primary intervals](grouped-bootstrap/V2_grouped_bootstrap_CIs.csv). Recomputed with PR #1’s paired source-group bootstrap, seed 42, 2,000 replicates; all twelve observed estimates and interval endpoints checked against its [reference table](grouped_bootstrap/results/confidence_intervals.csv) to absolute tolerance 1e-12. The selected cutoffs were 0.6115630813879099 (statistical) and 0.7257386147975922 (AlignScore).
- [Supplementary recall intervals](grouped-bootstrap/V_recall_at_fpr_CIs.csv). The same source groups are drawn for both models within a replicate, then the contract cutoff is selected again at each budget. These answer a different question than uncertainty at a frozen cutoff.
- [Fold spread](cross-validation/V_cv_fold_spread.csv), [generator counts and metrics](robustness/V3_subgroups_by_generator.csv), [matched CPU timing](efficiency/E1_efficiency.csv), and [pooled curves](figures/roc_pr_overlay.png).
- [Manuscript text and results tables](validation_manuscript_sections.md) give the primary findings, sample sizes and interpretation limits.
