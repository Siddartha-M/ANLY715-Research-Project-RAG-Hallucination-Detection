# ANLY715 data contract

## Source, cohort, and labels

The pinned RAGTruth revision is `1d52a81c9e28e79e252a1945d858eb8dfd975c23`. Join `response.jsonl` to `source_info.jsonl` by `source_id`. The input response's `id` becomes `response_id` in outputs. Read both IDs as strings and use `response_id` as the unique row key. The QA source supplies `source_info.question` and `source_info.passages`. The exact download URL and SHA-256 checksums are in [Phase 1 metadata](results/run_metadata.json) and [Phase 2 metadata](results/phase2/inference_metadata.json). [Pinned RAGTruth source](https://github.com/ParticleMedia/RAGTruth/tree/1d52a81c9e28e79e252a1945d858eb8dfd975c23/dataset)

Use `task_type == "QA"` and `quality == "good"`. The official `train` partition supplies 4,892 development responses from 839 source groups, with 1,546 positives and 3,346 negatives. The official `test` partition contains 875 eligible responses and is reserved for explicitly approved final evaluation. The strict binary `target` is 1 if the response has at least one annotation in `labels`, including `implicit_true`, and 0 if the list is empty. The target measures grounding in supplied evidence. Any alternative label definition belongs in a separately documented sensitivity analysis.

## Folds and leakage controls

The statistical experiments use shuffled five-fold `StratifiedGroupKFold` with seed 42 and `source_id` groups. Read the existing 1–5 fold assignments from [Phase 1 predictions](results/oof_predictions.csv). Each source belongs to exactly one validation fold. Fit learned preprocessing and supervised models using only that fold's training rows. Frozen scorers use the same IDs and labels for matched comparison. Generator identity and human annotations are excluded from prediction inputs. They may support evaluation and error analysis. The all-development fitted Phase 1 pipeline in [models/phase1](models/phase1/) is a reproduction artifact. The reported development estimates use the grouped fold models.

## Prediction artifacts

| File | Columns and interpretation |
|---|---|
| [Phase 1 OOF predictions](results/oof_predictions.csv) | `response_id, source_id, fold, target, fold_prevalence`, then 48 model score columns. `fold_prevalence` is the fitting fold's positive rate. `full_l2_C1` is the selected model's out-of-fold probability for class 1. |
| [Phase 2 development predictions](results/phase2/development_predictions.csv) | `response_id, source_id, fold, target, full_l2_C1, consistency_score, context_chunks, answer_sentences, pairs, max_untruncated_tokens, truncated_pairs, fallback_batches, truncated_claim_pairs, hallucination_score`. The copied baseline score matches Phase 1. AlignScore consistency increases with evidential support. `hallucination_score = 1 - consistency_score` and higher values rank stronger hallucination evidence. The AlignScore ranking score has no fitted probability calibration. |
| [Phase 2 CPU timing samples](results/phase2/cpu_latency_samples.csv) | `response_id, phase1_ms, consistency_score_cpu, alignscore_ms`. These are 48 matched development timing IDs. Timing is single-thread, one response per call, with ten warmups. |

In the Phase 2 audit columns, `pairs = context_chunks * answer_sentences`. `max_untruncated_tokens` is the maximum original token length of a pair. The other count columns record truncation or fallback in the shipped scorer.

## Metrics and operating points

Use AUROC and average precision for ranking. For each development FPR budget (5%, 10%, 20%, 30%), enumerate score cutoffs, maximize recall subject to observed FPR at or below budget, and retain the highest cutoff among recall ties. Classify scores greater than or equal to that cutoff as positive. Report the cutoff, observed FPR, recall, precision, F1, and specificity. Phase 2 also saves TN, FP, FN and TP. Use the saved CSV values at full precision for downstream application. Brier score, log loss and equal-width 10-bin ECE describe the raw score scale for AlignScore. Development-selected cutoffs are exploratory.

Phase 1 uses headers `FPR budget` and `FPR` in [its operating points](results/recall_at_fpr.csv). Phase 2 uses `fpr_budget` and `observed_fpr` in [its operating points](results/phase2/recall_at_fpr.csv). Read each archive with its actual headers.

## Integrating another detector

Export one row for each matched development ID with `response_id, source_id, fold, target` and a clearly named score column. Validate uniqueness, matching source/label/fold fields, coverage of all 4,892 IDs, and finite scores. Orient the comparison score so larger means more hallucination evidence. Keep raw scores and note any transform. Agree on how to handle detector failures before comparing metrics. Save new outputs separately from the Phase 1 and 2 archives.

Record data and model checksums or revisions, input fields and preprocessing, fold reuse, score direction, model or prompt configuration, packages, seed, hardware, commands, and runtime protocol. Freeze model configurations and development-selected thresholds before any approved held-out evaluation.
