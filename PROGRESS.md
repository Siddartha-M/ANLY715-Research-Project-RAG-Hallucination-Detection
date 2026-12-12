# Phase 1 progress

## Completed and validated

Re-executed the original notebook from a fresh kernel using the existing Windows `.venv`. The original dataset checksums, cohort counts, fold summaries, baseline metrics, threshold grid and fixed-FPR tables matched their saved outputs. Both baseline models reproduced to the displayed four decimals across all eight baseline metrics. The updated notebook also ran from a fresh local kernel, including downloading the pinned data into an empty cache. The saved out-of-fold predictions independently reproduce the exported metrics and fixed-FPR operating points. The notebook includes a self-contained Colab setup and uses relative paths. Execution was verified locally in Python 3.11.9.

The strict RAGTruth QA development cohort comprised 4,892 `quality == "good"` responses from 839 sources, including 1,546 positives. A positive had at least one annotated hallucination span, including `implicit_true`. The 875 official held-out responses were reserved. No paid calls were made. The source revision, SHA-256 values, seed, software versions and timing conditions are recorded in `results/run_metadata.json`.

## Development results

| Model | AUROC | Average precision | Brier | Log loss | 10-bin ECE |
|---|---:|---:|---:|---:|---:|
| Six-feature L2, C=1 | 0.7882 | 0.6433 | 0.1664 | 0.5021 | 0.0177 |
| Ten-feature L2, C=1 | 0.7970 | 0.6558 | 0.1630 | 0.4946 | 0.0182 |
| Six features + TF-IDF, L2, C=1 | 0.7883 | 0.6434 | 0.1663 | 0.5021 | 0.0138 |
| Ten features + TF-IDF, L2, C=1 | 0.7971 | 0.6550 | 0.1630 | 0.4949 | 0.0114 |
| Ten-feature L1, C=1 | 0.7973 | 0.6562 | 0.1629 | 0.4945 | 0.0170 |

Recommend the **ten-feature L2 logistic regression with C=1**. Its pooled average precision is 0.0004 below the highest-scoring configuration. The selection rule uses a practical 0.002 AP tolerance and favors avoiding TF-IDF, fewer features, and the original L2 setting in that order. This rule was set before the extended grid was run. At threshold 0.50, the selected model had 0.7655 accuracy, 0.6924 precision, 0.4644 recall, 0.9047 specificity and 0.5559 F1. The highest F1 on the 0.05-spaced sweep was 0.6154 at threshold 0.35, with 22.71% FPR.

| Development FPR budget | Observed FPR | Recall | Score threshold (rounded) |
|---:|---:|---:|---:|
| 5% | 4.93% | 32.79% | 0.611563 |
| 10% | 9.83% | 46.90% | 0.495062 |
| 20% | 19.93% | 63.00% | 0.370933 |
| 30% | 29.98% | 72.64% | 0.307608 |

Use the full-precision cutoffs in `results/recall_at_fpr.csv` for execution. The full TF-IDF model reached 74.26% recall at the 30% budget and slightly lower recall at the 10% and 20% budgets. TF-IDF gave no meaningful overall AP gain at C=1 and modestly reduced 10-bin ECE. The selected model's Brier and log loss improved on the training-fold prevalence comparator (0.2165 and 0.6246). The comparator had near-zero pooled ECE because its scores all fell in the same bin and their overall mean matched the observed rate.

The selected model's median single-response latency was **1.64 ms** and its 95th percentile was **1.99 ms** on one CPU thread across 200 development responses, after warmup. The timer included text feature extraction, feature assembly, scaling and prediction. These are local in-memory timings.

## Methodological decisions

- Reused the original five shuffled `StratifiedGroupKFold` folds with `source_id` groups and seed 42 for all 48 configurations. Fitted standardization inside each fold. The original ten deterministic features use the response and supplied context. Neither generator identity nor annotations enter the predictive features.
- Fitted one unigram TF-IDF vocabulary and IDF vector per training fold using its responses and one question and context per source. Computed answer–context and answer–question cosine similarity with the fitted vectorizer. The same fold transformations were reused across candidate models.
- Compared L2 with LBFGS and L1 with SAGA across C values from 0.001 to 100. At C=0.001, L1 shrank all ten original feature coefficients to zero in all five folds. For the selected model, Jaccard similarity (−1.582) and lexical recall (+1.193) had the largest mean standardized coefficients and retained their signs in every fold. Context word count, length ratio and unsupported-number count changed sign across folds.
- Selected fixed-FPR cutoffs over every pooled development score using the highest threshold among those that attained the best recall within budget. Assessed raw probabilities with Brier score, log loss and equal-width reliability bins. The selected model was fitted on all development rows for timing.

## Execution and artifacts

The original Colab export used notebook format 4.0. The updated notebook uses format 4.5 so new cells have valid IDs. The first runs completed their cells and saved valid outputs, then Windows reported an invalid handle during runner teardown. The final run explicitly closed the kernel and notebook output before process exit. The existing virtual environment passed `pip check`.

`requirements.txt` pins the analysis and notebook dependencies. `results/` contains the reproduction comparison, pooled and per-fold metrics, operating points, out-of-fold scores and fold assignments, calibration tables, coefficients, CPU timing samples, provenance and five plots.

## Limitations and next experiments

Selection and threshold estimation use the same development predictions, so small configuration differences and the observed operating rates are exploratory. Fold AP for the selected model ranged from 0.6112 to 0.7046. Correlated lexical features limit coefficient interpretation, and performance on newer generators remains untested. Latency depends on hardware and software.

Phase 2 uses the original AlignScore-base checkpoint in the default `nli_sp` mode. Tamber et al. confirm that HHEM-2.1-Open was trained on the RAGTruth training set, which overlaps this project's development cohort. The AlignScore-base checkpoint was uploaded on June 1, 2023, before the public RAGTruth release. AlignScore's MS MARCO supervision and RAGTruth QA's use of MS MARCO still leave possible source overlap. [EMNLP 2025, section 3](https://aclanthology.org/2025.emnlp-industry.54.pdf), [AlignScore paper, Table 1](https://aclanthology.org/2023.acl-long.634/), [original upload](https://huggingface.co/yzha/AlignScore/commit/305980e6d9de26a2a418f98805d42866ab281bcb), [RAGTruth paper, section 3.2](https://aclanthology.org/2024.acl-long.585/)

The LLM judge, optional cascade and approval-gated final evaluation remain pending. Freeze model configurations and development-selected thresholds before any approved held-out evaluation.

# Phase 2 progress

## Completed development experiment

Scored the original MIT-licensed AlignScore-base checkpoint on all 4,892 matched development responses from 839 source groups. The strict target, response IDs and Phase 1 fold assignments matched the original exports. The verifier used fixed weights and retrieved context and answer text. The final ranking score was `1 - consistency_score`. Phase 1 results were preserved. The held-out split was reserved and no paid calls were made.

The checkpoint is pinned to `305980e6d9de26a2a418f98805d42866ab281bcb` and was first uploaded June 1, 2023. The SHA-256 matched the original Hugging Face LFS object. The MIT-licensed upstream implementation is pinned to `a0936d5afee642a46b22f6c02a163478447aa493`. The 2023 paper describes RoBERTa-base trained in a unified mixture of 4.7 million examples across seven tasks. The author code identifies MS MARCO v2.1 training passage–query pairs as retrieval supervision. All 839 RAGTruth QA development sources are identified as MARCO. This establishes shared source provenance. Exact checkpoint-training query or passage overlap remains unknown. [Original checkpoint](https://huggingface.co/yzha/AlignScore/commit/305980e6d9de26a2a418f98805d42866ab281bcb), [AlignScore paper](https://aclanthology.org/2023.acl-long.634/), [training generator](https://github.com/yuh-zha/AlignScore/blob/a0936d5afee642a46b22f6c02a163478447aa493/generate_training_data.py#L1016-L1059)

## Development comparison

| Model | AUROC | Average precision | Raw Brier | Raw log loss | Raw 10-bin ECE |
|---|---:|---:|---:|---:|---:|
| Statistical baseline | 0.7970 | 0.6558 | 0.1630 | 0.4946 | 0.0182 |
| AlignScore-base nli_sp | 0.7684 | 0.5062 | 0.1876 | 0.5647 | 0.0699 |

AlignScore fold average precision ranged from 0.4562 to 0.5398. Raw error and calibration diagnostics describe the scoring scale. AlignScore's sentence-averaged score was used for ranking and was never fitted to the RAGTruth labels.

| FPR budget | Baseline observed FPR | Baseline recall | AlignScore observed FPR | AlignScore recall | AlignScore threshold |
|---:|---:|---:|---:|---:|---:|
| 5% | 4.93% | 32.79% | 4.96% | 6.60% | 0.72573861 |
| 10% | 9.83% | 46.90% | 9.95% | 27.49% | 0.53032112 |
| 20% | 19.93% | 63.00% | 19.96% | 54.79% | 0.40133357 |
| 30% | 29.98% | 72.64% | 29.95% | 72.77% | 0.33017087 |

Thresholds use the best recall at or below each budget, with the highest cutoff used for ties. All eight operating points were independently recomputed and all 4,892 exported scores were reconciled with the inference cache. The full-precision values are in `results/phase2/recall_at_fpr.csv`. These are development-selected cutoffs.

## Default nli_sp and truncation

The pinned code uses NLTK English Punkt to split both context and answer in `nli_sp`. The context heuristic derives a target chunk count from approximately 350 whitespace words, then groups consecutive complete sentences. Each answer sentence is paired with every context chunk. The three-way head produces aligned-class probabilities. The response score averages each answer sentence's maximum over the context chunks. Averaging can dilute a single unsupported sentence in a longer answer.

The paired RoBERTa limit is 512 tokens including special tokens. The tokenizer first truncates context. If a claim cannot be retained, upstream scoring retries the relevant tokenizer batch with longest-first truncation. Across 46,584 pairs, 247 were truncated in 94 responses (1.92%). The longest original pair was 713 tokens. The cohort had 0 fallback batches and 0 truncated claim pairs. The synthetic reference check exercised both context truncation and claim fallback. [Pinned inference](https://github.com/yuh-zha/AlignScore/blob/a0936d5afee642a46b22f6c02a163478447aa493/src/alignscore/inference.py#L54-L96)

## Runtime, execution and validation

- GPU pilot: 64 seeded development responses (639 pairs) in 3.23 s on a NVIDIA GeForce RTX 3060 Laptop GPU, with 1053 MiB peak PyTorch allocation. Maximum CUDA FP16-versus-FP32 score difference was 0.000414. The run was stopped after 128 committed scores and resumed from that point. The resumed segment took 283.9 s for 4,764 responses, including preprocessing and excluding model load and database writes.
- CPU timing. Completed 48 matched Phase 1 responses in FP32 with one CPU thread, one response per call and ten warmups. AlignScore took 6162.78 ms median and 22014.30 ms at p95. The saved Phase 1 times for the same IDs were 1.67 ms median and 1.94 ms at p95. The largest CPU-versus-GPU score difference across those IDs was 0.000414. The 48 IDs were the fixed prefix of the original seeded timing order. The p95 is descriptive on this small sample.
- Upstream parity: 13 cases in FP32, including synthetic long-input cases, matched the pinned reference scoring path to a maximum absolute difference of 0.00000054.
- The first run exposed an unsupported RoBERTa attention setting in Transformers 4.40.2. Version 4.46.3 supports SDPA for RoBERTa and is pinned with the corresponding tokenizer. The earlier 200-response CPU attempt exited with a native Windows access violation before exporting timings. The final attempt used a fixed 48-response subset with per-response commits. Numerical checks compare the optimized path against the upstream eager FP32 path. The source assets, weights, data hashes, runtime versions and hardware are recorded in `results/phase2/`. Reproduction commands are in `phase2/README.md`. Validation ran locally in the existing Windows environment.

The LLM judge, optional cascade and approval-gated held-out evaluation remain pending.

## Independent offline reproducibility audit (V1)

Added [an artifact-only audit](experiments/reproducibility/README.md) and
[execution record](experiments/reproducibility/audit_report.json). On macOS with
Python 3.11.14 and pinned analysis dependencies, the audit reconciled 4,892 paired
development responses, 839 source groups and 1,546 positives, with each source
confined to one of the five validation folds. Both pooled ranking metric rows,
all ten Phase 2 fold metric rows and all eight fixed-FPR operating points matched
the archives within 1e-12. The selected Phase 1 baseline ranking metrics and
operating thresholds also matched. Seven corruption/threshold regression tests
and `pip check` passed.

This checks saved artifacts only. Raw-data cohort/annotation verification,
fresh-kernel notebook reproduction, training, inference, calibration and latency
remain outside this audit's scope. It introduces no methodological changes,
new inference calls or held-out evaluation. Colab execution is unverified.

## Paired grouped uncertainty analysis (V2 implementation)

Implemented and executed [paired source-group bootstrap](experiments/grouped_bootstrap/README.md)
on the archived development predictions. With seed 42, all 2,000 attempts were
valid (zero single-class skips). Each draw resamples all 839 source groups with
replacement, preserves response multiplicities and pairing, and computes AUROC,
AP, recall and FPR at the frozen archived 5% cutoffs. Two-sided percentile 95%
intervals for the baseline-minus-AlignScore differences were AUROC
0.0286 [0.0144, 0.0436], AP 0.1496 [0.1212, 0.1770], and recall
0.2620 [0.2335, 0.2887]. Full-precision intervals, per-replicate metrics, cutoffs,
input/source hashes, runtime package versions and invalid-draw policy are saved
in `experiments/grouped_bootstrap/results/`. Six dedicated tests validate group
multiplicity, weighted/expanded equivalence, paired deltas, deterministic row
ordering, invalid-draw accounting and input validation.

These are conditional development intervals: models are not refitted, cutoffs
are not retuned, and development selection uncertainty is not corrected. Raw-data
D1 validation and team review remain pending. Existing scores, folds, labels and
thresholds are preserved; held-out evaluation remains approval-gated.

## Team handoff checkpoint

- The master notebook preserves all original Phase 1 cells and outputs and now includes a saved Phase 2 report. Only the new artifact-reading cells were executed in a fresh local Windows kernel (Python 3.11.9). They display development metrics, fixed-FPR recall and three figures from local files. Colab execution remains unverified.
- The Phase 1 `full_l2_C1` pipeline was refitted once on the same 4,892 development responses using the original notebook's feature and pipeline definitions. The Joblib export and JSON sidecar are in `models/phase1/`. Reloading preserved the scaler and classifier types, settings, numeric state, class order and feature order exactly. This establishes prediction equivalence without scoring any responses. The fitted model supports future work. Development estimates continue to come from the saved grouped out-of-fold predictions.
- The root README records the environment, artifact layout and explicit regeneration commands. Downloaded checkpoints, datasets, resumable databases, temporary files and local environments are excluded from the handoff. PyCharm settings remain available in the local project.
- Phase 1 and Phase 2 are complete. Phase 3, optional cascade experiments and approval-gated held-out evaluation are pending. The literature review and final research deliverables also remain open.

### PR #2 validation revision

Integrated the PR #1 offline audit and paired bootstrap. Both validation commands check archived inputs before analysis. The manuscript reports observed estimates and fixed-cutoff intervals as primary; retuned cutoffs are supplementary. The generator table includes positive counts and identifies the AUROC reversals for Mistral, GPT-3.5 and GPT-4. Commands, provenance and artifact links are in [the validation summary](experiments/VALIDATION_SUMMARY.md). Development scores and archived CPU timings only; held-out evaluation remains pending.

## Task T1 final held-out evaluation (Research Version 1.0)

The frozen protocol was explicitly approved and executed once. The run completed at 2026-12-06T21:48:50.555299+00:00 on NVIDIA GeForce RTX 3060 Laptop GPU in 83.6 seconds. All 875 eligible official QA test responses (150 source groups, 160 positives) had unique paired predictions. The two frozen detectors and eight development-derived cutoffs were applied as specified. No model, calibration, or threshold changes used held-out data.

[Frozen protocol and command](experiments/final-evaluation/README.md). The local official run is in `experiments/final-evaluation/runs/official-t1/` and includes the completion marker, predictions, result tables, curves, provenance and checksums. An independent reconciliation matched the complete cohort and labels, overall and subgroup metrics, all eight confusion matrices and operating points, and all 30 paired source-bootstrap interval rows. The official run directory is Git-ignored to preserve the local artifacts separately.

## Development and held-out comparison

| Detector | Development AUROC | Held-out AUROC | Development AP | Held-out AP | Dev. recall | Held-out recall | Dev. FPR | Held-out FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Statistical baseline | 0.7970 | 0.8081 | 0.6558 | 0.5330 | 32.79% | 31.25% | 4.93% | 4.06% |
| AlignScore-base nli_sp | 0.7684 | 0.7996 | 0.5062 | 0.3860 | 6.60% | 7.50% | 4.96% | 3.36% |

Recall and FPR use the frozen cutoffs selected at the 5% development budget. The two cohorts are shown descriptively.

- Paired statistical-minus-AlignScore difference in AUROC: +0.0085 (95% CI -0.0313 to +0.0468).
- Paired statistical-minus-AlignScore difference in average precision: +0.1470 (95% CI +0.0473 to +0.2237).
- Paired statistical-minus-AlignScore difference in primary recall: +0.2375 (95% CI +0.1382 to +0.3333).
- Paired statistical-minus-AlignScore difference in primary FPR: +0.0070 (95% CI -0.0200 to +0.0311).

Intervals condition on the frozen detectors and cutoffs. Development FPR budgets identify how cutoffs were selected. The test FPRs are observed results. The two-detector comparison constitutes Research Version 1.0. LLM judging and hybrid routing are separate future research extensions.

## Research Version 1.0 technical handoff

The master notebook now displays the frozen held-out metrics and intervals, all four operating points and confusion counts, generator results, ROC/PR curves, the development CPU comparison, and the post hoc error analysis. The publication summaries are separate copies of checksum-verified aggregate results; the official run remains intact.

The error audit covered all 875 responses at the frozen primary cutoffs. It identified 103 disagreements, including 45 positive responses detected only by logistic regression and seven detected only by AlignScore. Six cases were chosen by the deterministic post hoc distance-to-cutoff procedure documented in the [error analysis](experiments/final-evaluation/ERROR_ANALYSIS.md). Labels and cutoffs were preserved.

The complete notebook executed from a fresh local Windows kernel in an isolated repository snapshot. The held-out sections only read saved artifacts. Colab compatibility was assessed from portable relative paths, input requirements and a Python 3.11 display environment. A live Colab runtime was not tested.

[Manuscript material](experiments/final-evaluation/MANUSCRIPT.md) is ready for integration. LLM judging and hybrid routing remain deferred extensions.

## Final documentation checkpoint — December 12, 2026

This checkpoint records current status. Earlier entries reflect the status at their original checkpoints.

- Research Version 1.0 experiments are complete, including the approved frozen held-out evaluation, grouped statistical validation, matched CPU efficiency comparison, and descriptive error analysis.
- Research Version 1.0 is published in the public repository. The release includes the frozen protocol, implementation, and archived results.
- The [six-cell saved-results notebook](Review_Research_V1.ipynb) executed successfully in hosted Google Colab on CPU. Its final check verified recall and observed false-positive rates against all eight saved confusion matrices. This verification covers the archived-results workflow. Independent end-to-end training and inference reproduction remains unverified.
- Literature synthesis is complete and integrated into finalized manuscript v1.4, with five confirmed authors. The presentation was submitted separately through Canvas. The finalized individual contribution statement is in manuscript v1.4. Final manuscript submission remains unconfirmed.
- LLM judging and hybrid routing are deferred research extensions.
