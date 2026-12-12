# Contributing to ANLY715

## Start here

Clone the public research release.

~~~powershell
git clone https://github.com/Siddartha-M/ANLY715-Research-Project-RAG-Hallucination-Detection.git
cd ANLY715-Research-Project-RAG-Hallucination-Detection
git switch main
git pull --ff-only
git switch -c docs/short-description
~~~

Replace the branch example with a name that describes your work. Use `research/<topic>`, `analysis/<topic>`, `docs/<topic>`, or `fix/<topic>` for new branches.

Use the [README setup commands](README.md#local-environment-and-saved-results) with Python 3.11. To review the checkpoint, open the saved notebook or the CSV and PNG files in `results/` and `results/phase2/`. Run the [Review_Research_V1.ipynb](Review_Research_V1.ipynb) from the checkout root to reproduce the saved report.

For explicit regeneration, use the [Phase 1 commands](README.md#regenerate-phase-1) or [Phase 2 commands](README.md#regenerate-phase-2-from-the-command-line) in a separate checkout or branch. Phase 2 scoring downloads the pinned checkpoint (about 1.97 GB) and may take substantial time. Match the archived environment when comparing timings.

- **Verified locally.** Windows with Python 3.11.9. The original Phase 2 GPU run used PyTorch 2.6.0 with CUDA 12.4. The notebook's saved Phase 2 display cells were verified in a fresh local kernel.
- **Colab saved-results review.** Open the [review notebook](https://colab.research.google.com/github/Siddartha-M/ANLY715-Research-Project-RAG-Hallucination-Detection/blob/main/Review_Research_V1.ipynb) and run all cells in a standard CPU runtime. See the README for separate experimental reproduction steps.

## Team workspaces

Use Microsoft Teams for the shared manuscript, literature coordination, presentation, and team communication. Use GitHub for code, reproducible analyses, figures, experimental artifacts, and technical contribution tracking.

See the [project status in the README](README.md#project-status) for the current release and deliverable status.

## Branches, reviews, and experiments

- Work on a branch and open a pull request into `main`. Direct pushes to `main` are prohibited by team convention. Use focused commits such as `Audit threshold equality on development`.
- In the PR, link the task, summarize the change, list commands actually run and their outcomes, link artifacts, and document limitations and deviations. Ask for a teammate's review before merging. Raise cohort, label, fold, or threshold changes with the team before implementing them.
- Keep exploratory scripts, notebooks, and reports in an agreed task-specific location. `experiments/<topic>/` is a suggested path when new work needs one. Keep downloads, caches, credentials, and local environments out of Git. Share compact configs, summaries, and reproducible outputs.
- Coordinate master notebook edits with the team. Run exploratory work in a separate notebook or script. When a notebook PR is necessary, name the cells it changes, coordinate a single editor for that section, and preserve saved checkpoint cells and outputs unless the team agrees to replace them.
- Record the data revision and checksums, cohort/IDs, fold map, model and checkpoint, seed, dependency versions, command and arguments, hardware and timing protocol, score direction, metrics, and output paths. Distinguish local verification from untested environments. Follow the [data contract](DATA_CONTRACT.md) and keep the held-out split reserved.

Choose work together using [TASKS.md](TASKS.md). Log roles and evidence in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

For a lightweight offline check of the archived development predictions, see
the [V1 reproducibility audit](experiments/reproducibility/README.md). It validates
paired IDs, grouped folds, ranking metrics and operating points without model downloads.
