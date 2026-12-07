# T1 final evaluation

Research Version 1.0 was evaluated once and is complete. The public [archived results](../../results/final-evaluation/) are the official report. This file preserves the historical execution procedure. The fitted model binary and local official run are omitted from the public export. The display notebook does not need them.

The protocol is frozen against `28b85fd`. Run only after the research owner explicitly approves held-out evaluation. Use Python 3.11, the repository's pinned requirements and the Phase 2 CUDA 12.4 environment. The evaluator checks the original scikit-learn and Phase 2 package versions. It requires existing checksum-verified RAGTruth files and Phase 2 assets, including the extracted English Punkt files under `data/alignscore/nltk_data`. It does not fetch inputs or call an API.

From the repository root in PowerShell, after approval:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B -u experiments/final-evaluation/evaluate.py --approved-held-out
```

The official run directory is `experiments/final-evaluation/runs/official-t1`. The runner reserves it exclusively, refuses to reuse it, and writes `COMPLETE` only after writing all outputs and metadata. If a run fails after reserving the directory, preserve it and review the failure before any separately authorized retry. An incomplete directory has `STARTED` and lacks `COMPLETE`. Output directories are ignored by Git.

## Frozen analysis

- RAGTruth revision `1d52a81c9e28e79e252a1945d858eb8dfd975c23`. Evaluate official test rows with QA sources and good quality. The strict label is positive for any annotated hallucination span, including implicit labels. Require 875 held-out responses and disjoint response and source IDs from development.
- Use the saved ten-feature, StandardScaler plus L2 logistic regression model with C=1, trained on the full 4,892-row development cohort. Use the original AlignScore-base checkpoint, frozen `nli_sp`, the pinned RoBERTa and Punkt assets, CUDA FP16 autocast, and microbatches of 32. Statistical class-1 probability and one minus AlignScore consistency orient both scores toward hallucination.
- Use the exact eight cutoffs in `protocol.json` with score greater than or equal to the cutoff. The shared development audit checks maximum recall and the highest-cutoff tie rule. Test labels never select or change a cutoff or calibrate scores. FPR on the test cohort is an observed outcome.
- Primary comparison uses the 5% development budget and reports statistical minus AlignScore. Reuse the merged paired source-group percentile bootstrap with 2,000 attempts and seed 42. Keep group multiplicity and the same sampled groups for both models and all budgets. Report ranking intervals once and recall/FPR intervals at all four cutoffs, with paired differences. Skip and log single-class draws. Report point estimates for the other operating metrics and descriptive subgroup counts and metrics. Precision and F1 use zero for a zero denominator. Subgroup ranking metrics are blank when either class is absent. Intervals condition on the fixed fitted models and thresholds and exclude training and selection uncertainty.

## Outputs and readiness

- `predictions.csv` contains IDs, strict labels, generator, both detector scores and AlignScore tokenization diagnostics. It excludes raw response text and context.
- `overall_metrics.csv`, `operating_points.csv`, `bootstrap_intervals.csv`, and `generator_metrics.csv` contain the numeric results. The operating table includes all confusion counts.
- `roc_pr.png`, `manuscript_tables.md`, and `run_metadata.json` contain the pooled figure, formatted tables, and the execution, model, software, hardware, provenance and checksum record.

Run the synthetic and archived-development checks independently of the official entry point:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s experiments/final-evaluation -p test_readiness.py -v
```

Expected wall time with the cached assets and the Phase 2 GPU is about 2–4 minutes. This is an estimate from the archived development scoring rate and development reporting runs. AlignScore's possible MS MARCO source overlap remains a limitation.
