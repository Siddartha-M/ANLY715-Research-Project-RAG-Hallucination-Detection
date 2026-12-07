# Contributions and leadership

Choose leads collaboratively. Leads coordinate review and integration, and team members can contribute across research areas. The proposed structure has approximately five active members and allows the existing developer to lead both Data and Methods. The table is for confirmed names only.

| Leadership area | Confirmed lead | Coordination focus |
|---|---|---|
| Data | SMarella | Cohort, annotations, provenance and data contract |
| Literature | | Related work, citations and research positioning |
| Methods | SMarella | Detector design and experiment integration |
| Validation | Naresh Anbazhagan | Reproducibility, evaluation and leakage review |
| Writing | | Manuscript integration and claim checks |
| Presentation | | Slides, figures, rehearsal and delivery |

## Contribution log

Use this GitHub log for technical contribution tracking. Record one row per contribution or related set of deliverables, and link supporting commits, PRs, or artifacts. Use the shared manuscript in Microsoft Teams for the final individually attributable contribution statement.

| Team member | Agreed role | Manuscript sections | Code authored | Analyses performed | Validation or review | Evidence |
|---|---|---|---|---|---|---|
| Naresh Anbazhagan | Validation | Drafted Methods 3.4 (validation) and the Results text on uncertainty, efficiency, and robustness (experiments/validation_manuscript_sections.md) | experiments/run_validation.py, experiments/run_validation_extended.py | V1 metric reproduction; reproduced PR #1’s primary fixed-cutoff paired bootstrap; supplementary retuned recall intervals; five-fold cross-validation spread; E1 matched-CPU efficiency; V3 per-generator robustness; ROC and PR comparison figure | Reconciled all reported development metrics exactly; quantified uncertainty with grouped bootstrap over source groups; verified the RAGTruth join by checksum; flagged development-only scope pending the approved held-out run (T1) | branch validation/evaluation-uncertainty-robustness; experiments/reproducibility, grouped-bootstrap, cross-validation, efficiency, robustness, figures; VALIDATION_SUMMARY.md |
| suryanshsoni27 | Offline audit and bootstrap contributor | | experiments/reproducibility/, experiments/grouped_bootstrap/ | V1 saved-artifact audit and V2 paired source-group bootstrap at frozen cutoffs | Reconciled paired predictions, metrics and operating points and added regression tests | Research Version 1.0 source PR #1, commits 91a2340 and 26b7225 |

## Work already evidenced in the repository

| Checkpoint | Work recorded | Evidence |
|---|---|---|
| Phase 1 | Statistical baselines, grouped validation, operating points, model selection and fitted-pipeline handoff | Checkpoint `a15bfe2`, [master notebook](ANLY715_RAGTruth_Baseline.ipynb), [Phase 1 results](results/) and [model metadata](models/phase1/full_l2_C1.json) |
| Phase 2 | Matched AlignScore-base comparison, provenance and truncation audit, upstream parity and CPU timing | Checkpoint `6066a09`, [Phase 2 implementation](phase2/), [verification manifest](results/phase2/verification.json) and [progress log](PROGRESS.md) |

These entries record repository evidence. Add individual credit when the team confirms the contribution.
