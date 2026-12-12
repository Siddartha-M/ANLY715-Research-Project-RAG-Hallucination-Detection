# Research tasks

Research Version 1.0 experiments and manuscript integration through v1.2 are complete. Workstream leadership is confirmed. Final contribution review, submission review, and confirmation of presentation delivery and assignment submission remain open.

## Completed checkpoint

Phase 1 reproduced the statistical baselines and selected the ten-feature L2 logistic regression. Phase 2 scored the matched development cohort with the pinned AlignScore-base verifier and archived parity, fixed-FPR results, and CPU timing. See [PROGRESS.md](PROGRESS.md), [Phase 1 results](results/), and [Phase 2 results](results/phase2/).

## Task definitions

P0 is essential to the research deliverables, P1 is valuable if time permits, and P2 is optional. The completed T1 evaluation used explicit approval and a frozen methodology. Use Microsoft Teams for the shared manuscript, literature coordination, presentation, and team communication. Use GitHub for code, reproducible analyses, figures, experimental artifacts, and technical contribution tracking. Suggested GitHub paths can be created when the relevant task starts. Dependency IDs indicate what must be available before the final deliverable, even when drafting can start earlier.

| ID / priority | Objective | Deliverable | Suggested workspace | Dependencies | Completion criteria |
|---|---|---|---|---|---|
| D1 / P0 | Verify cohort, split, IDs and annotation rules | Audit note and row/group-count checks | GitHub (`experiments/data-audit/`) | Pinned data and fold artifacts | Verify development counts, source grouping, quality filter and strict label with documented discrepancies. |
| M1 / P0 | Review statistical detector and its errors | Baseline review and representative error cases | GitHub (`experiments/statistical-review/`) | Phase 1 OOF scores, D1 for final interpretation | Reconcile saved results and describe failure patterns at a documented operating point. |
| M2 / P0 | Review semantic detector and its errors | AlignScore error review and truncation/provenance notes | GitHub (`experiments/semantic-review/`) | Phase 2 predictions and audit, D1 for final interpretation | Compare errors on matched response IDs and report truncation and possible MS MARCO overlap as limitations. |
| L1 / P0 | Establish the research position | Annotated bibliography and related-work outline | Microsoft Teams (literature coordination) | None | Support the research gap and comparison choices with actual citations. |
| V1 / P0 | Independently verify reproducibility | Checklist, commands, versions and outcome log | GitHub (`experiments/reproducibility/`) | README, archived results | A second researcher reconciles scores and reported metrics and identifies which workflows were executed. |
| E1 / P0 | Compare detection performance and computational efficiency | Matched performance and latency table with methods note | GitHub (`experiments/efficiency/`) | Phase 1 and 2 artifacts, V1 | Use identical IDs and units, document the 48-response timing sample and report unmeasured costs explicitly. |
| F1 / P0 | Prepare figures and explanatory cases | Labeled ROC/PR, operating-point or timing figures and illustrative QA examples | GitHub (figures and figure-generation analysis) | E1, M1/M2 for examples | Figures agree with archived tables and examples identify retrieved evidence and error types. |
| W1 / P0 | Draft and integrate the manuscript | Final research report with methods, results, limitations, citations and a contribution statement | Microsoft Teams (shared manuscript) | L1, D1, E1, F1 and V2 for final version | Claims trace to evidence and distinguish development from any approved test results. Report statistical uncertainty with grouped confidence intervals, document reproducibility through data and model versions, commands and artifacts, and include a contribution statement that attributes work to individual members. |
| P1 / P0 | Prepare and rehearse the presentation | Slides, speaking notes and timed rehearsal | Microsoft Teams (slides and rehearsal) | E1, F1 and W1 summary | Prepare and rehearse a coherent five-minute presentation. Record confirmed delivery separately. |
| J1 / P1 | Assess a locally executable LLM judge | Fixed prompt, structured score schema, development pilot and runtime record | GitHub (`experiments/local-judge/`) | D1, method review, suitable hardware | Record model revision, inference parameters, parse failures and comparison against the same development IDs. Paid calls require approval. |
| V2 / P0 | Estimate sampling uncertainty with paired grouped bootstrap | Confidence intervals and seed/replicate log | GitHub (`experiments/grouped-bootstrap/`) | D1 and paired predictions | Resample `source_id` groups with replacement, preserve pairing and document how invalid replicates were handled. |
| V3 / P1 | Examine robustness and subgroups | Subgroup tables with counts and error patterns | GitHub (`experiments/robustness/`) | D1, M1 and M2 | Report support by group and qualify sparse slices. Use generator identity only in analysis. |
| H1 / P2 | Test hybrid or selective detection | Development routing policy and performance–cost table | GitHub (`experiments/selective-detection/`) | Reviewed base detectors, matched scores | Document routing rule, coverage, recall and latency against standalone detectors. |
| T1 / P0 (approval-gated) | Evaluate frozen methods on the official held-out split | Final metrics, operating points and grouped intervals | GitHub (`experiments/final-evaluation/`) | Explicit approval and methodology freeze, including model configurations and thresholds | Apply the frozen protocol once and document every result and deviation. |

## Research Version 1.0 status

| Status | Tasks |
|---|---|
| Complete | D1 cohort and strict-label audit, M1/M2 descriptive held-out error analysis, V1 archived result reconciliation, local notebook checks and hosted Colab saved-results verification, E1 matched CPU benchmark, V2 paired grouped intervals, V3 descriptive generator results, F1 evaluation curves and explanatory cases, T1 single approved frozen evaluation, L1 literature synthesis, W1 manuscript integration through v1.2. |
| Pending confirmation or review | W1 final individual contribution wording, approval for new public attribution, and submission review. P1 presentation preparation is documented. Final slide and rehearsal status, presentation delivery, and assignment submission remain unconfirmed. |
| Deferred research extensions | J1 LLM judge and H1 hybrid routing. |

T1 uses the accepted Research Version 1.0 outputs. The held-out cases are descriptive and post hoc.
