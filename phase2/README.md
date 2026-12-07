# AlignScore-base Phase 2

Run from the ANLY715 project root with the Phase 1 `results/oof_predictions.csv` and `results/latency_samples.csv` present. Install the pinned requirements into the existing environment. The CUDA run below was performed with PyTorch 2.6.0 + CUDA 12.4, using the official corresponding PyTorch wheel. The one-thread CPU benchmark uses the same Python environment.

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

For a CPU-only inference run, use `infer --device cpu --threads 1` and allow a longer runtime. The reference check also accepts `--device cpu`. The commands were verified locally on Windows. Colab execution remains unverified. For Colab, use a Python 3.11 or 3.12 runtime, open the project root, install `phase2/requirements.txt`, then use the same module commands with `python` in place of the Windows virtual-environment path. CUDA scoring requires a CUDA-enabled PyTorch wheel and compatible runtime. The 1.97 GB public checkpoint, tokenizer, code, sentence tables and public RAGTruth inputs are downloaded into `data/` as needed and verified by SHA-256. No credentials are required.

The SQLite cache at `data/alignscore/development_scores.sqlite3` commits batches of up to 64 responses. Rerunning the same inference command resumes by response ID. `--stop-after 128` stops after the first 128 committed responses and can be omitted to finish the run. A different model, asset, software, source file or hardware configuration requires a fresh cache, which can be obtained by moving the prior cache aside. The output is written to `results/phase2/` after all expected responses have scores.

## Scoring and validation

The project loads the published weights without retraining. The pinned upstream `Inferencer` applies NLTK Punkt to both texts in `nli_sp`. The context is grouped into consecutive sentence chunks using the context's whitespace word count and an approximate 350-word target. Each answer sentence is paired with each chunk. The model takes the maximum aligned-class probability over chunks and averages those maxima over answer sentences. The encoder input is capped at 512 RoBERTa tokens including special tokens. The original default truncates the context first and falls back to longest-first for a tokenizer batch when retaining the claim is impossible.

The inference wrapper uses the original checkpoint's encoder, pooler and three-way head. It omits unused output heads, batches by pair length after tokenization, and uses dynamic padding. The upstream parity script runs pinned reference splitting, truncation, reduction and full checkpoint forward logic on seeded and synthetic inputs. The GPU runtime pilot compares FP16 autocast with FP32 scores. CPU timing uses FP32, one response per call, 48 IDs from the start of the original seeded Phase 1 timing order and 10 warmups. Each completed CPU timing is saved before the next starts. The same command resumes it. Timing includes in-memory sentence splitting, tokenization, model inference and aggregation. Use the full precision cutoffs in the CSV when reproducing operating points.

The fixed verifier is evaluated on the same development labels and fold assignments as the statistical baseline. Scores are oriented as `1 - consistency_score` for ranking. Raw Brier, log loss and ECE are descriptive diagnostics for this score, which is a sentence-averaged consistency complement. The 5%, 10%, 20% and 30% FPR cutoffs are estimated on development and serve as exploratory operating points.

