# ANLY 715 — RAG hallucination detection

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Siddartha-M/ANLY715-Research-Project-RAG-Hallucination-Detection/blob/main/Review_Research_V1.ipynb)

This project tests whether inexpensive statistical features can detect hallucinations in retrieval-augmented question answering with performance competitive with a semantic verifier. The comparison measures detection performance, operating points, and inference cost.

The development cohort is the 4,892 good-quality QA responses from the official RAGTruth training split. A response is positive when any hallucination span is annotated, including `implicit_true`. Five stratified folds group by `source_id`. The approved final evaluation of the official 875-response test cohort is archived in this release. [RAGTruth repository](https://github.com/ParticleMedia/RAGTruth)

## Public research release

Research Version 1.0 is the completed experimental release. This public export is based on source commit `ae330b5`. It includes the code, tabular results, figures, frozen protocol and contributor credits. The [provenance record](results/final-evaluation/provenance.json) identifies the official held-out run. The release excludes corpus text, downloaded assets, and the fitted binary. The [third-party notices](THIRD_PARTY_NOTICES.md) describe upstream terms and attribution.

| Held-out model | AUROC | Average precision | Recall at primary frozen cutoff | Observed FPR |
|---|---:|---:|---:|---:|
| Ten-feature logistic regression | 0.8081 | 0.5330 | 31.25% | 4.06% |
| AlignScore-base | 0.7996 | 0.3860 | 7.50% | 3.36% |

The primary cutoffs were selected under the 5% development FPR budget. The held-out paired bootstrap interval includes zero for the AUROC difference. Average precision and primary recall favor logistic regression. See the [archived intervals](results/final-evaluation/bootstrap_intervals.csv) and [manuscript material](experiments/final-evaluation/MANUSCRIPT.md).

## Project status

The experiments, statistical validation, efficiency comparison, and descriptive error analysis are complete. Manuscript v1.4 is final, with five confirmed authors. The group presentation was submitted separately through Canvas. Final manuscript submission has not been confirmed. See [TASKS.md](TASKS.md) for deliverable status and [CONTRIBUTING.md](CONTRIBUTING.md) for work on future extensions.

## Current results

| Development model | AUROC | Average precision | Recall at 5% FPR budget | Matched CPU median |
|---|---:|---:|---:|---:|
| Phase 1 ten-feature L2 logistic regression | 0.7970 | 0.6558 | 32.79% | 1.67 ms |
| Phase 2 AlignScore-base `nli_sp` | 0.7684 | 0.5062 | 6.60% | 6.16 s |

Phase 1 reproduced the original baselines and compared 48 feature and regularization configurations on identical folds. The selected model uses the full ten statistical features, `StandardScaler`, and L2 logistic regression with `C=1`. Phase 2 used frozen AlignScore-base weights on the same development responses. The matched CPU comparison uses 48 responses, one thread, and one response per call. The fixed FPR cutoffs were chosen on development data. Exact overlap between AlignScore's MS MARCO supervision and RAGTruth QA source text remains unknown. [AlignScore paper](https://aclanthology.org/2023.acl-long.634/)

## Repository layout

| Path | Contents |
|---|---|
| [Review_Research_V1.ipynb](Review_Research_V1.ipynb) | CPU notebook for reviewing and checking saved Version 1.0 results |
| [ANLY715_RAGTruth_Baseline.ipynb](ANLY715_RAGTruth_Baseline.ipynb) | Master notebook with the Phase 1 recipe and saved development and held-out results |
| [phase1/export_pipeline.py](phase1/export_pipeline.py) | Refit and export the selected pipeline from the pinned Phase 1 cohort |
| [models/phase1/](models/phase1/) | Feature order, frozen model configuration, checksum and provenance |
| [phase2/](phase2/) | Pinned AlignScore scorer, resumable inference, CPU benchmark, parity and reporting |
| [results/](results/) and [results/phase2/](results/phase2/) | Development predictions, metrics, figures, and validation records |
| [RESEARCH_PLAN.md](RESEARCH_PLAN.md) and [PROGRESS.md](PROGRESS.md) | Study design, checkpoints, limitations and remaining work |

The local environment, IDE files, cached datasets, downloaded weights, resumable databases and scratch work stay outside the handoff file set. Public datasets and model assets are retrieved and checksum-verified when the relevant reproduction commands need them.

## Local environment and saved results

The experiments and Phase 2 notebook display cells were verified locally on Windows with Python 3.11.9. The original Phase 2 GPU run used PyTorch 2.6.0 with CUDA 12.4. For hosted verification of the archived results, use the dedicated saved-results workflow below.

From the repository root in PowerShell, create an environment only if one is absent and install the base dependencies.

```powershell
if (!(Test-Path '.venv/Scripts/python.exe')) { py -3.11 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Open the master notebook to view the saved tables and figures. To refresh the display, select the project interpreter and run the Phase 2 and final Version 1.0 display cells from the repository root. They read local CSV, JSON and PNG files.

## Full experimental reproduction

Use a disposable checkout and the pinned environment above. The steps below regenerate development experiments and may download pinned public inputs. They do not rerun the official held-out evaluation.

### Regenerate Phase 1

The following command runs the original Phase 1 notebook cells in a fresh kernel, recomputes Phase 1 development exports and saves a separate executed notebook. Use it when regenerating Phase 1 is intended.

```powershell
.\.venv\Scripts\python.exe -c "import os, sys, nbformat; from pathlib import Path; from jupyter_client import KernelManager; from nbclient import NotebookClient; scratch = Path('.phase1-work'); scratch.mkdir(exist_ok=True); nb = nbformat.read('ANLY715_RAGTruth_Baseline.ipynb', as_version=4); nb.cells = [c for c in nb.cells if c.id.startswith('phase1-')]; km = KernelManager(kernel_name='python3'); km.kernel_spec.argv[0] = sys.executable; NotebookClient(nb, km=km, timeout=600).execute(cwd=str(Path.cwd())); nbformat.write(nb, scratch / 'phase1-reproduced.ipynb'); os._exit(0)"
```

To recreate the omitted fitted pipeline, start from a clean release checkout and install all versions in `requirements.txt`. The exporter uses the archived Phase 1 response IDs and strict labels, fetches the pinned RAGTruth inputs if absent, validates their checksums, and fits on the complete 4,892-response development cohort. The notebook and result displays do not require the fitted model.

```powershell
.\.venv\Scripts\python.exe -m phase1.export_pipeline
```

The export takes a numeric DataFrame with columns in the order recorded in `full_l2_C1.json`. The master notebook defines the text feature extractor. The pipeline contains the fitted scaler and classifier, with class `1` denoting hallucination. Load the Joblib file only from a trusted checkout, using the pinned scikit-learn version. The full-development refit is suitable for reproducing the model configuration. Reported development metrics come from the grouped out-of-fold predictions in `results/oof_predictions.csv`. Serialization was verified by comparing the exact fitted state and feature order after reloading. The binary and its generated sidecar are written under `models/phase1/`. Run the exporter in a disposable copy to preserve the archived sidecar. If the regenerated binary matches the original SHA-256, copy only the Joblib binary into a separate local checkout for tests that require it. Keep the archived JSON sidecar in that checkout because it is part of the frozen protocol. The released protocol retains the SHA-256 of the original fitted binary. Refit results on another platform can differ at the byte level, and the original held-out evaluator requires the frozen artifact fingerprints. The archived held-out results are the release record.

### Regenerate Phase 2 from the command line

Run these commands explicitly when fresh scoring or benchmarking is intended. The notebook display section runs independently of this pipeline.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r phase2/requirements.txt
$env:HF_HOME = Join-Path (Get-Location) 'data/alignscore/hf_cache'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -u -m phase2.run_alignscore infer --device cuda:0 --microbatch 32 --amp
.\.venv\Scripts\python.exe -u -m phase2.benchmark_cpu --samples 48
.\.venv\Scripts\python.exe -m phase2.verify_reference --device cuda:0
.\.venv\Scripts\python.exe -m phase2.evaluate_alignscore
```

Inference checks the saved Phase 1 response IDs, downloads the pinned public assets if needed (the checkpoint is about 1.97 GB), and resumes with the same arguments and compatible local cache. The evaluator and notebook can consume the archived predictions. See the [Phase 2 instructions](phase2/README.md) for CPU-only options, provenance and cache behavior.

## Research Version 1.0

The [paired source-group bootstrap](experiments/grouped_bootstrap/README.md)
adds development confidence intervals for both models and their paired
differences, using 2,000 seeded group resamples and the frozen archived cutoffs.
It runs offline from the saved predictions.

The official held-out evaluation is complete. The published [summary artifacts](results/final-evaluation/) and [master notebook](ANLY715_RAGTruth_Baseline.ipynb) contain the result tables and curves. The official run directory remains a separate, ignored local archive. [Error analysis](experiments/final-evaluation/ERROR_ANALYSIS.md) documents the frozen-cutoff strata and selected cases. [Manuscript material](experiments/final-evaluation/MANUSCRIPT.md) summarizes the findings.

From a checkout root, run the final notebook display cells with pandas and IPython to read the archived tables, ROC/PR figure, and error analysis. This path needs no GPU or model weights. Run the full notebook only in an isolated copy because Phase 1 regenerates development artifacts. The artifact display cells use relative paths and standard notebook display APIs.

The [supplementary development diagnostics](supplementary/diagnostics/) document the post hoc predictor summaries, VIF checks, and grouped spline sensitivity used in manuscript v1.6. The Research Version 1.0 experiments and held-out results remain frozen.

### Saved-results review in Colab

1. Open [the review notebook](https://colab.research.google.com/github/Siddartha-M/ANLY715-Research-Project-RAG-Hallucination-Detection/blob/main/Review_Research_V1.ipynb).
2. Connect to a standard CPU runtime and choose **Runtime → Run all**. The setup cell clones the public main branch and sets the working directory automatically.
3. Confirm that the development and held-out tables, efficiency comparison, ROC/PR curves, error strata, and confusion-matrix verification are displayed.

The review uses pandas, NumPy and IPython from the standard Colab environment. It reads committed result files without downloading datasets or model assets. It works locally from the checkout root by opening [Review_Research_V1.ipynb](Review_Research_V1.ipynb). All six code cells successfully ran in hosted Google Colab on CPU, including verification of recall and observed FPR against all eight saved confusion matrices. This verification covers saved results. Independent end-to-end reproduction of training and inference remains unverified.

LLM judging and hybrid routing are deferred extensions outside Research Version 1.0.

### Key scholarly references

- Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)
- Niu et al. (2024), RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models. [ACL Anthology](https://aclanthology.org/2024.acl-long.585/)
- Zha et al. (2023), AlignScore: Evaluating Factual Consistency with a Unified Alignment Function. [ACL Anthology](https://aclanthology.org/2023.acl-long.634/)
