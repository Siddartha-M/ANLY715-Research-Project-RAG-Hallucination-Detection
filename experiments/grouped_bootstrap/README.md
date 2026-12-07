# V2: paired source-group bootstrap

This adds sampling uncertainty to the existing development comparison, using the
V2 design in [TASKS.md](../../TASKS.md). It consumes saved scores and requires no
new inference, model downloads, paid calls or held-out evaluation.

From the repository root, using the analysis environment documented in the
[offline audit](../reproducibility/README.md):

```sh
.venv/bin/python -m experiments.grouped_bootstrap.run --replicates 2000 --seed 42
.venv/bin/python -m unittest experiments.grouped_bootstrap.test_bootstrap -v
```

Windows: replace `.venv/bin/python` with `.venv\Scripts\python.exe`. Colab: use
`python` from the checkout root after installing the same dependencies. These
environments have not been executed. `--confidence` changes the interval level;
`--output-dir` selects a separate output directory. The archived `results/`
directory is protected from writes. Input reconciliation runs before sampling.

Each attempt draws 839 `source_id` groups with replacement. All responses within
a selected group remain together, and repeated groups receive their full
multiplicity. Identical row weights are applied to both models. Weighted metrics
avoid materializing duplicate rows; tests compare them with explicit duplication,
including tied scores. The same seed produces the same draws even if the input
CSV row order changes.

For each model, compute AUROC, average precision, recall and FPR. Recall/FPR use
the **frozen archived development-selected 5% FPR cutoff**, with `score >= cutoff`.
Thresholds are never optimized within a bootstrap replicate. Consequently a
replicate's observed FPR can exceed 5%. For each metric, compute the baseline
minus AlignScore difference within each paired replicate before taking quantiles.
Two-sided 95% percentile intervals use NumPy's linear quantiles. Single-class
replicates are skipped, counted, and not replaced; fewer than two valid draws
causes failure. Seed, attempted/valid/skipped counts, cutoffs, versions, command,
source checksum and input checksums are recorded.

## Executed development results

macOS ARM64 / Python 3.11.14, seed 42: **2,000 valid of 2,000 attempts**, zero
single-class skips. All six bootstrap tests passed.

| Metric | Statistical baseline (95% CI) | AlignScore (95% CI) | Paired difference (95% CI) |
|---|---|---|---|
| AUROC | 0.7970 [0.7824, 0.8116] | 0.7684 [0.7528, 0.7828] | 0.0286 [0.0144, 0.0436] |
| Average precision | 0.6558 [0.6260, 0.6858] | 0.5062 [0.4803, 0.5354] | 0.1496 [0.1212, 0.1770] |
| Recall at frozen cutoff | 0.3279 [0.3006, 0.3544] | 0.0660 [0.0511, 0.0816] | 0.2620 [0.2335, 0.2887] |
| FPR at frozen cutoff | 0.0493 [0.0413, 0.0578] | 0.0496 [0.0400, 0.0599] | -0.0003 [-0.0128, 0.0122] |

Full precision: [intervals](results/confidence_intervals.csv),
[replicate metrics](results/replicates.csv), [metadata](results/metadata.json).

These intervals describe source sampling variability conditional on the saved
development scores and selected cutoffs. They do not include model refitting
uncertainty or correct for model/threshold selection on this same cohort. They
are not held-out generalization estimates. Matching exported cohort fields does
not independently establish raw data filters or annotation semantics; D1 remains
pending. No claim of final V2 approval or team ownership is implied.
