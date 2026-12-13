# ANLY715 supplementary diagnostics verification

Public release checked at `c239f53139ee0db70886350b5358b2c94d627053`. The supplementary analysis was confined to official RAGTruth development responses.

| Objective | Status | Evidence |
|---|---|---|
| 1. Verify supplementary diagnostics | **PASS** | Exact cohort, descriptive statistics, regression-based VIFs, plot reproduction, baseline and spline OOF metrics verified. The findings and qualifications were incorporated into manuscript v1.6. |
| 2. Verify dataset re-access | **PASS** | Both pinned files were downloaded directly from upstream on December 12, 2026, and both SHA-256 hashes matched the Phase 1 archive. |

## Cohort and numerical reconciliation

Reconstructed 4,892 eligible good-quality QA development responses from 839 source groups. The target was positive for any recorded hallucination span, including `implicit_true`, yielding 1,546 annotated positives and 3,346 benchmark negatives. Response IDs were complete and unique, and the response ID, source ID and label matched the OOF archive row for row. The ten features came from the checksum-verified Phase 1 definitions.

Every supplied mean, sample SD, standardized mean difference, and regression-based VIF matched to the CSV's four-decimal precision. Each mean and SD below is **supplied = independently computed**, rounded directly to four decimals. The full-precision comparison includes both values and their differences.

| Predictor | Positive mean ± SD | Negative mean ± SD | Supplied VIF | Independent VIF |
|---|---:|---:|---:|---:|
| answer_word_count | 152.3803 ± 62.6404 | 110.4854 ± 54.0784 | 9.6059 | 9.6059 |
| context_word_count | 242.0660 ± 85.0036 | 246.5858 ± 86.6005 | 4.8047 | 4.8047 |
| length_ratio | 0.6927 ± 0.3629 | 0.4817 ± 0.2605 | 11.3684 | 11.3684 |
| lexical_precision | 0.5753 ± 0.1449 | 0.7125 ± 0.1670 | 7.8381 | 7.8381 |
| lexical_recall | 0.4507 ± 0.1579 | 0.4409 ± 0.1825 | 34.1989 | 34.1989 |
| jaccard_similarity | 0.3350 ± 0.1206 | 0.3751 ± 0.1549 | 37.9591 | 37.9591 |
| answer_number_count | 5.0382 ± 3.9619 | 3.1901 ± 3.4894 | 2.2907 | 2.2907 |
| unsupported_number_count | 1.2911 ± 1.8883 | 0.4567 ± 1.1589 | 5.2259 | 5.2259 |
| unsupported_number_ratio | 0.1705 ± 0.2182 | 0.0656 ± 0.1567 | 4.0586 | 4.0586 |
| unsupported_bigram_ratio | 0.6777 ± 0.1514 | 0.5428 ± 0.1944 | 6.6334 | 6.6334 |

## VIF and the plotted diagnostic

An ordinary least-squares auxiliary regression with an intercept predicted each standardized feature from the other nine. VIF was calculated as total sum of squares divided by residual sum of squares, equivalent to `1/(1 − R²)`. All ten features varied. The standardized predictor matrix had rank **10/10**, and the intercept-augmented design had rank **11/11**. The smallest singular value was **8.0709** and the condition number was **16.6536**. There was no exact or numerically near-exact linear dependency in this design. Collinearity was nevertheless substantial for Jaccard similarity (VIF 37.9591), lexical recall (34.1989) and length ratio (11.3684). Jaccard similarity and lexical recall had Pearson correlation 0.9374. Interpret the L2 detector as a predictor and avoid attributing independent effects to individual coefficients.

The reviewed script's correlation-matrix pseudoinverse agrees here because the matrix is full rank. Its implementation does not check rank or constants. With exact linear dependence, a pseudoinverse can return finite diagonal values that are invalid as conventional VIFs. The verified table uses auxiliary regressions.

The supplied and replayed plot PNGs decoded to **identical pixels**. The panels use pooled development responses, up to ten quantile bins per predictor, and empirical log-odds with 0.5 added to each outcome count. For the unsupported-number count and ratio, ties reduced the plots to three populated bins. The panels show marginal associations and suggest possible nonlinear patterns. They do not hold the other predictors fixed, account for source clustering in uncertainty, or test linearity of the multivariable conditional logit. The figure is described as **Marginal empirical log-odds by predictor bin**. The supplied filename `logit_linearity.png` is retained for provenance.

## Source-grouped development OOF checks

Recreated all five original assignments using shuffled stratified source-grouped folds with seed 42 and verified exact agreement with the archived fold IDs. Every response received one validation prediction and no source group crossed the training/validation boundary. The original `StandardScaler` and L2 `lbfgs` logistic regression (`C=1`, `max_iter=2000`) reproduced every archived OOF score exactly. The reviewer used `max_iter=5000`; both linear versions converged to identical scores.

| Development model | Pooled AP | Pooled AUROC |
|---|---:|---:|
| Archived and refitted ten-feature L2 model | 0.6558294461 | 0.7970284072 |
| Post hoc cubic-spline L2 sensitivity | 0.6632263705 | 0.8075694637 |
| Spline minus original | +0.0073969244 | +0.0105410565 |

The spline pipeline specified cubic splines with four quantile knot positions per input, no spline bias column, standardization, and L2 logistic regression (`C=1`). The audit verified that every fold's fitted knot values and scaler means came from its training partition. The unsupported-number count and ratio had coincident zero knots in all five folds. Four of the 50 generated basis columns were constant, leaving centered rank 46/50 in each training fold. The regularized pipeline produced finite scores and converged in all folds. This is a reproducible sensitivity result for the specified basis, including its coincident knots. The point differences describe ranking on the same development cohort. They do not establish statistical superiority, show which conditional effect is nonlinear, or justify changing the frozen model or thresholds. No spline was evaluated on held-out data.

## Verified dataset re-access

Pinned upstream revision `1d52a81c9e28e79e252a1945d858eb8dfd975c23`. Both computed hashes matched `results/run_metadata.json` and the archived Phase 1 model metadata. Times are download completion times in Eastern Standard Time (UTC−05:00). The original experimental acquisition date was not recorded.

| Filename | Completion on December 12, 2026 | Bytes | Computed and expected SHA-256 |
|---|---|---:|---|
| `response.jsonl` | 18:48:02.7978986 EST | 21,458,735 | `e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073` |
| `source_info.jsonl` | 18:48:03.9293808 EST | 15,117,971 | `0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b` |

## Manuscript table reconciliation

Direct rounding of the full-precision negative-class standard deviations yields 0.260 for length ratio and 0.183 for lexical recall. All other displayed Table 3 values checked during verification agreed at their reported precision. Manuscript v1.6 incorporates the supplementary verification.

## Supporting files

- [Reproduction instructions and artifact inventory](README.md)
- [Independent predictor comparison](verified/predictor_comparison.csv), [marginal bin data](verified/marginal_log_odds_bins.csv), and [reviewer plot](supplied/logit_linearity.png)
- [Development OOF scores](verified/development_oof_check.csv), [fold and spline verification](verified/verification.json), and [dataset re-access manifest](verified/dataset_reaccess.json)

The evaluation artifacts, frozen protocol, and held-out results were preserved. Held-out and AlignScore inference were outside the scope of the audit.
