# Research Version 1.0 manuscript material

## Results

The official held-out QA cohort contained 875 good-quality responses from 150 source groups, including 160 responses with at least one annotated hallucination span (18.3%). Both frozen detectors scored every response. On this cohort, the ten-feature logistic detector achieved AUROC 0.8081 and average precision (AP) 0.5330. AlignScore-base achieved AUROC 0.7996 and AP 0.3860. The paired source-bootstrap AUROC difference was +0.0085 (95% CI −0.0313 to +0.0468). The AP difference was +0.1470 (95% CI +0.0473 to +0.2237), favoring the statistical detector.

At cutoffs selected on development under a 5% false-positive-rate (FPR) budget, the statistical detector found 50 of 160 positives and flagged 29 of 715 negatives. AlignScore found 12 positives and flagged 24 negatives. Recall was 31.25% versus 7.50%, with a paired difference of +23.75 percentage points (95% CI +13.82 to +33.33). Observed held-out FPR was 4.06% versus 3.36%, a paired difference of +0.70 percentage points (95% CI −2.00 to +3.11). The 5% budget describes development threshold selection. Held-out FPR was measured after applying those cutoffs. At the cutoff selected under the 30% development budget, AlignScore had higher observed recall (75.00% versus 69.38%), and the paired recall interval included zero.

On a separate benchmark of 48 matched development responses, median single-thread CPU inference was 1.67 ms for logistic regression and 6,163 ms for AlignScore, a ratio of approximately 3,690. These in-memory timings exclude retrieval and model loading. They describe the archived CPU configuration and do not estimate end-to-end or GPU speedup.

## Discussion

AUROC summarizes discrimination across the full ranking. The held-out paired interval leaves the direction and magnitude of the AUROC difference uncertain. AP emphasizes precision over the positive-class recall range and showed a clear advantage for the statistical detector on this cohort. AP declined from development for both detectors as prevalence fell from 31.6% to 18.3%. Comparing raw AP across cohorts cannot isolate a change in ranking quality. The fixed-cutoff result addresses a specific operating decision. The statistical detector recovered substantially more positives at the two primary development-selected cutoffs, with a modestly higher observed false-positive rate and an uncertain paired FPR difference.

The detectors disagreed on 103 responses. Among positive responses, logistic regression alone detected 45, AlignScore alone detected seven, and both missed 103. The illustrative cases show missed specific unsupported details inside otherwise grounded responses, an instruction reversal caught only by AlignScore, and an apparent annotation omission where both detectors flagged an unsupported conclusion. These cases were selected mechanically near the frozen decision boundaries and examined post hoc. The examples motivate interpretation of errors rather than changes to the detectors in this study.

## Limitations

The results concern the official good-quality RAGTruth QA test partition and six generators. Generator-level estimates are descriptive, with only one GPT-4 positive and five GPT-3.5 positives. The strict grounding label can mark externally plausible claims when the retrieved evidence does not establish them, and human annotations can omit unsupported claims. AlignScore's MS MARCO supervision leaves possible source overlap with RAGTruth QA. Bootstrap intervals condition on the two frozen fits and thresholds and reflect source sampling on this cohort. The CPU timings come from a small development sample and a single hardware configuration.

## Conclusion

For this RAGTruth QA cohort, the ten-feature statistical detector achieved higher held-out AP and recovered more annotated hallucinations at the primary frozen cutoffs while requiring substantially less inference time in the matched CPU benchmark. The held-out data leave the overall AUROC difference uncertain. This two-detector comparison is Research Version 1.0. LLM judging and hybrid routing are deferred research extensions.
