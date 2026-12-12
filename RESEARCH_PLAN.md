# Research Plan — RAG Hallucination Detection

## Final status

- The presentation was shortened to five minutes and submitted separately through Canvas.
- The literature review is complete and integrated into finalized manuscript v1.4. Manuscript submission has not been confirmed.
- The [saved-results review notebook](Review_Research_V1.ipynb) was successfully verified in hosted Google Colab. That verification covers saved results.
- Research Version 1.0 experiments, including the held-out evaluation, are complete and frozen.

The plan below records the original research and deliverable requirements. For current deliverable status, the finalized manuscript and [README](README.md#project-status) take precedence over historical planning statements.

## Research objective

Investigate whether computationally inexpensive hallucination detection methods can achieve competitive performance relative to pretrained semantic verifiers and LLM-based judges in retrieval-augmented question-answering systems.

Evaluate detection performance, computational cost, and inference latency.

## Dataset

Official repository:
https://github.com/ParticleMedia/RAGTruth

Use the question-answering subset.

Original QA dataset:
- 5,934 responses.
- 989 source groups.
- Six generating LLMs.

Primary analytical cohort:
- Include only responses with quality == "good".
- 5,767 responses.
- 4,892 training responses.
- 875 held-out test responses.
- 839 training source groups.
- 1,546 positive training responses.
- 3,346 negative training responses.

## Prediction target

Binary response-level hallucination detection.

- 1: At least one human-annotated hallucination span.
- 0: No annotated hallucination spans.

Use strict groundedness as the primary definition, including implicit_true annotations.

Consider a relaxed target as a secondary sensitivity analysis.

The task concerns groundedness relative to supplied evidence, not universal factual correctness.

## Validation methodology

- Preserve official dataset splits.
- Five-fold StratifiedGroupKFold.
- Group by source_id.
- Random seed 42.
- Reuse identical folds across statistical models.
- Fit all learned preprocessing exclusively within training folds.
- Use development data for model and threshold selection.
- Reserve held-out evaluation until explicit approval.

## Completed experiments

The existing notebook contains:

- Dataset acquisition and feasibility checks.
- Analytical cohort construction.
- Annotation analysis.
- Ten engineered statistical features.
- Exploratory feature analysis.
- Multicollinearity analysis.
- Reduced six-feature logistic regression.
- Full ten-feature logistic regression.
- Grouped out-of-fold evaluation.

Verified full-model development results:

- Accuracy: 0.7655
- Precision: 0.6924
- Recall: 0.4644
- Specificity: 0.9047
- F1: 0.5559
- AUROC: 0.7970
- Average precision: 0.6558

The reproduced values come from the grouped out-of-fold estimates in the Phase 1 artifacts.

### Phase 1 — Statistical baseline (complete)

- Reproduced the original baseline results and compared 48 feature and regularization configurations on identical folds.
- Evaluated thresholds, fixed-FPR recall, TF-IDF features, coefficient stability and calibration.
- Selected the ten-feature L2 logistic regression with C=1. The all-development refit is in `models/phase1/` with its feature order, configuration and provenance.

### Phase 2 — Pretrained verifier (complete)

Use the original AlignScore-base checkpoint with the documented `nli_sp` mode. HHEM-2.1-Open was trained using the RAGTruth training split, which contains this project's development cohort. The replacement reduces the risk of direct exposure to benchmark responses and annotations. The original AlignScore-base weights were uploaded June 1, 2023, before RAGTruth's December 31, 2023 preprint and January 2024 corpus release. AlignScore's published training mixture includes MS MARCO, the upstream source for RAGTruth QA. The authors' generator uses MS MARCO v2.1 training passage–query relevance pairs. No checkpoint-level list of training pairs was located, so exact query or passage overlap is unknown. [EMNLP 2025, section 3](https://aclanthology.org/2025.emnlp-industry.54.pdf), [AlignScore paper, Table 1](https://aclanthology.org/2023.acl-long.634/), [checkpoint upload](https://huggingface.co/yzha/AlignScore/commit/305980e6d9de26a2a418f98805d42866ab281bcb), [RAGTruth paper, section 3.2](https://aclanthology.org/2024.acl-long.585/), [AlignScore training generator](https://github.com/yuh-zha/AlignScore/blob/a0936d5afee642a46b22f6c02a163478447aa493/generate_training_data.py#L1016-L1059)

- Pin the MIT-licensed checkpoint at `305980e6d9de26a2a418f98805d42866ab281bcb` and MIT-licensed reference implementation at `a0936d5afee642a46b22f6c02a163478447aa493`. Record checksums, tokenizer and sentence-splitter versions. [Model card](https://huggingface.co/yzha/AlignScore), [pinned source](https://github.com/yuh-zha/AlignScore/tree/a0936d5afee642a46b22f6c02a163478447aa493)
- Score the same 4,892 development IDs as the statistical baseline. Give AlignScore the retrieved passages as context and generated response as claim. Use `1 - consistency_score` for hallucination ranking.
- Preserve the upstream sentence splitting, context chunking, three-way alignment head and aggregation. Audit the 512-token pair behavior, including evidence truncation and claim truncation under the fallback.
- Run a representative runtime pilot, then resumable inference. Compare pooled development average precision, AUROC and recall at the same 5%, 10%, 20% and 30% false positive rate budgets. Use a fixed 48-response subset of the Phase 1 timing IDs for warm one-thread CPU latency with one response per call.
- Preserve Phase 1 results and record the Phase 2 scores, operating points, timing, provenance and plots separately. Keep the official test split reserved. Checkpoint and aggregation are fixed for Phase 2.

The master notebook displays archived Phase 2 metrics and figures from `results/phase2/`. The archive includes matched CPU timings, the tokenizer audit and upstream parity checks. The artifact display ran in a fresh local Windows kernel. Colab execution remains unverified. Reproduction commands are in the root README.

## Research Version 1.0 and deferred extensions

The two frozen detectors were evaluated once on the official 875-response held-out QA cohort after approval. The [published summaries](results/final-evaluation/) contain ranking and operating-point metrics, observed FPRs, paired source-bootstrap intervals, generator slices and curves. The [post hoc error analysis](experiments/final-evaluation/ERROR_ANALYSIS.md) uses saved predictions and retains the original labels and thresholds. The Phase 1 and Phase 2 development checkpoints remain preserved.

The reported efficiency comparison uses the archived matched CPU benchmark. LLM judging, API cost experiments and hybrid routing are deferred to separate future research. They are outside Research Version 1.0.

## Evaluation metrics

- AUROC
- Average precision
- Precision
- Recall
- Specificity
- False positive rate
- F1-score
- Calibration
- Inference latency
- Computational and API costs

## Scientific limitations

- RAGTruth uses older generating models.
- Lexical mismatches are imperfect proxies for hallucination.
- Human annotations may contain uncertainty.
- Potential pretrained model contamination must be investigated.
- Research novelty has not yet been established through literature review.
- Do not claim statistical significance without appropriate analysis.

## Deliverables

The final research report and presentation are both due **December 7, 2026**.

- Reproducible Google Colab-compatible notebook.
- Experimental results and figures.
- Approximately 4,000-word research manuscript.
- Ten-minute group presentation.
- Contribution documentation.

Prioritize a complete, defensible experimental comparison over unnecessary extensions.
