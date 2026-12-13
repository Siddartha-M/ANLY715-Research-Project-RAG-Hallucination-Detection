# Supplementary development diagnostics

This package records post hoc, development-only checks used in manuscript v1.6. Research Version 1.0 remains frozen at its original experimental configuration. The audit used the Phase 1 inputs and definitions in public commit `c239f53139ee0db70886350b5358b2c94d627053`.

## Scope and method

- Rebuild the 4,892 good-quality RAGTruth QA development responses from checksum-pinned files. Verify response IDs, source IDs, strict annotation labels and all five grouped fold assignments against the Phase 1 archive.
- Verify classwise means, sample standard deviations and VIFs for ten predictors. The independent VIF uses an auxiliary regression with an intercept, and reports matrix rank and constants.
- Refit the original ten-feature L2 logistic regression and a post hoc cubic-spline variant on the same source-grouped folds. Fit scalers and spline knots within training folds. Compare development out-of-fold (OOF) scores.

## Artifacts and provenance

| File | Contents |
|---|---|
| [verify_diagnostics.py](verify_diagnostics.py) | Independent audit using the archived Phase 1 definitions |
| [supplied/](supplied/) | Reviewer script, four-decimal CSV and original image, preserved byte for byte |
| [verified/predictor_comparison.csv](verified/predictor_comparison.csv) and [correlations](verified/predictor_correlations.csv) | Supplied and full-precision independently computed descriptives and VIFs, with predictor correlations |
| [verified/marginal_log_odds_bins.csv](verified/marginal_log_odds_bins.csv) and [reviewer plot](supplied/logit_linearity.png) | Bins, counts and marginal empirical log-odds, plus the reproduced figure’s original source |
| [verified/development_oof_check.csv](verified/development_oof_check.csv) and [verification.json](verified/verification.json) | Development identifiers, labels, scores, baseline and spline metrics, fold checks, and design diagnostics |
| [verified/dataset_reaccess.json](verified/dataset_reaccess.json) | Upstream revision, re-access timestamps and matching SHA-256 hashes. The initial experimental acquisition date was unrecorded. |
| [verified/environment_versions.txt](verified/environment_versions.txt) and [reviewer replay log](verified/reviewer_stdout.txt) | Verification environment and output from replaying the unchanged reviewer script |
| [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md) | Findings and interpretation used for manuscript v1.6 |

## Reproduce the independent audit

Run the following from the repository root in PowerShell 7 with Python 3.11.9 on `PATH`. This creates a new scratch directory and environment, downloads the two upstream containers into scratch, checks both hashes, then regenerates development-only outputs in scratch. The two whole upstream containers are needed for the checksums. Only eligible development rows enter the analysis. No model weights or GPU are required.

```powershell
$repo = (Get-Location).Path
$supp = Join-Path $repo 'supplementary/diagnostics'
$audit = Join-Path ([IO.Path]::GetTempPath()) ('anly715-diagnostics-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path (Join-Path $audit 'data'), (Join-Path $audit 'supplied'), (Join-Path $audit 'verified') | Out-Null
Copy-Item -LiteralPath (Join-Path $supp 'supplied/descriptives_vif.csv') -Destination (Join-Path $audit 'supplied')

python -m venv (Join-Path $audit '.venv')
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
$venvPython = if ($IsWindows) { '.venv/Scripts/python.exe' } else { '.venv/bin/python' }
$auditPython = Join-Path $audit $venvPython
$pins = @(Get-Content -LiteralPath (Join-Path $supp 'verified/environment_versions.txt') | Select-Object -Skip 1)
& $auditPython -m pip install @pins
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }

$manifest = Get-Content -Raw -LiteralPath (Join-Path $supp 'verified/dataset_reaccess.json') | ConvertFrom-Json
foreach ($entry in $manifest.files) {
    $target = Join-Path (Join-Path $audit 'data') $entry.file
    Invoke-WebRequest -Uri $entry.url -OutFile $target -ErrorAction Stop
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $target).Hash -ne $entry.sha256) {
        throw "Unexpected SHA-256 for $($entry.file)"
    }
}

& $auditPython -B (Join-Path $supp 'verify_diagnostics.py') --repo $repo --audit $audit --commit c239f53139ee0db70886350b5358b2c94d627053
if ($LASTEXITCODE -ne 0) { throw 'Supplementary verification failed' }
Get-ChildItem -LiteralPath (Join-Path $audit 'verified')
```

Compare `predictor_comparison.csv`, `development_oof_check.csv` and `verification.json` with the archived copies under `verified/`. Expected development AP/AUROC are **0.6558/0.7970** for the baseline and **0.6632/0.8076** for the exploratory spline model. The published re-access manifest records the original verification download timestamps; a new run does not update it.

### Optional reviewer replay

The original script writes its CSV and PNG to its working directory. Use the same PowerShell session to give it a separate scratch directory containing copies of the inputs.

```powershell
$replay = Join-Path $audit 'reviewer-replay'
New-Item -ItemType Directory -Path $replay, (Join-Path $replay 'phase1'), (Join-Path $replay 'results') | Out-Null
Copy-Item -LiteralPath (Join-Path $repo 'phase1/export_pipeline.py') -Destination (Join-Path $replay 'phase1')
Copy-Item -LiteralPath (Join-Path $repo 'results/run_metadata.json'), (Join-Path $repo 'results/oof_predictions.csv') -Destination (Join-Path $replay 'results')
Copy-Item -LiteralPath (Join-Path $repo 'ANLY715_RAGTruth_Baseline.ipynb') -Destination $replay
Copy-Item -LiteralPath (Join-Path $audit 'data') -Destination $replay -Recurse
$previousMplConfig = $env:MPLCONFIGDIR
Push-Location -LiteralPath $replay
try {
    $env:MPLCONFIGDIR = Join-Path $replay 'matplotlib-cache'
    & $auditPython -B (Join-Path $supp 'supplied/assumption_diagnostics.py')
    if ($LASTEXITCODE -ne 0) { throw 'Reviewer replay failed' }
} finally {
    $env:MPLCONFIGDIR = $previousMplConfig
    Pop-Location
}
```

## Interpretation limits

The reviewer’s pseudoinverse VIF agrees with auxiliary regressions for this full-rank matrix. It can return invalid finite VIFs for rank-deficient inputs. The original plot filename is retained for provenance. The panels show marginal binned relationships and cannot establish conditional logit linearity. Coincident quantile knots for two predictors yielded four constant spline-basis columns in each fold. Spline scores are exploratory development results. They do not change model selection, operating thresholds or the frozen held-out evaluation.
