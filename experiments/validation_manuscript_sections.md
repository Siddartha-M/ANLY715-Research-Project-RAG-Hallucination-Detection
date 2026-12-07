# Validation results for the team manuscript

## Methods

Both detectors were evaluated on the same 4,892 development responses (1,546 positives; 839 source groups). The statistical detector used out-of-fold predictions from five source-grouped folds. The frozen AlignScore verifier scored the same responses. Larger scores indicate stronger evidence of hallucination. At each development false-positive-rate (FPR) budget, we included scores equal to the cutoff and selected the highest cutoff attaining maximum feasible recall. Generator identity was used only to describe subgroups.

We resampled source groups with replacement 2,000 times (seed 42), keeping all responses from each sampled source and using the same draws for both models. Point estimates come from the observed development cohort. The primary 95% percentile intervals hold each model’s development-selected 5% cutoff fixed; the FPR may change across resamples. Paired differences were computed within each draw. A supplementary analysis reselected cutoffs within each draw at the 5% and 10% budgets.

## Results

| Development metric | Statistical estimate [95% CI] | AlignScore estimate [95% CI] | Paired difference [95% CI] |
|---|---|---|---|
| AUROC | .797 [.782, .812] | .768 [.753, .783] | .029 [.014, .044] |
| Average precision | .656 [.626, .686] | .506 [.480, .535] | .150 [.121, .177] |
| Recall, frozen cutoff | .328 [.301, .354] | .066 [.051, .082] | .262 [.233, .289] |
| FPR, frozen cutoff | .0493 [.0413, .0578] | .0496 [.0400, .0599] | −.0003 [−.0128, .0122] |

Differences are statistical minus AlignScore. At nearly the same observed false-alarm rate, the statistical detector caught about 26 additional hallucinated answers per 100 positive answers. Across the five folds, mean AUROC (SD) was .799 (.014) for the statistical detector and .768 (.008) for AlignScore. Mean average precision was .658 (.035) and .508 (.032), respectively. Fold SD describes variation across folds. The [ROC and precision–recall curves](figures/roc_pr_overlay.png) show the pooled development comparison.

## Results by generator

| Generator | Responses | Positives | Statistical AUROC | AlignScore AUROC | Statistical AP | AlignScore AP |
|---|---:|---:|---:|---:|---:|---:|
| GPT-3.5 Turbo 0613 | 789 | 70 | .709 | .724 | .293 | .158 |
| GPT-4 0613 | 811 | 41 | .609 | .617 | .079 | .075 |
| Llama 2 13B Chat | 834 | 360 | .729 | .694 | .677 | .591 |
| Llama 2 70B Chat | 833 | 283 | .730 | .699 | .632 | .504 |
| Llama 2 7B Chat | 822 | 445 | .739 | .695 | .754 | .705 |
| Mistral 7B Instruct | 803 | 347 | .740 | .773 | .695 | .619 |

AlignScore had higher observed AUROC for Mistral, GPT-3.5 and GPT-4. The statistical detector led on AUROC for the three Llama generators and on average precision for all six. These are descriptive comparisons. GPT-4 had only 41 positives and GPT-3.5 had 70, limiting precision. Average precision also depends on subgroup prevalence.

## Efficiency and limits

On 48 matched, single-thread CPU timings, median latency was 1.67 ms per response for the statistical detector and 6,163 ms for AlignScore. The ratio of medians was about 3,690. This describes the archived hardware and in-memory inference protocol; it excludes model loading and retrieval. The intervals condition on the saved development scores and do not include refitting or model-selection uncertainty. The official held-out split remains reserved. No held-out performance is claimed.
