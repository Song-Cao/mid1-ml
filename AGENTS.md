# Working rules for this repository

This file governs all automated contributions. Read `docs/project_overview.md` for
scientific context before writing code, and the relevant `docs/plans/NN_*.md` for the
step you are implementing.

## 1. Authority of the step plan

Each unit of work has a plan under `docs/plans/`. The plan is binding for:

- model definitions (architecture, layer sizes, loss, optimiser settings),
- data manipulation (filters, thresholds, splits, label definitions, feature construction),
- file layout and public function signatures.

If the plan is wrong or infeasible, stop and ask. Do not substitute your own design for any
of the above.

Everything else is yours to decide: helper functions, internal refactors, logging,
plot styling, test structure, error handling. Decide, implement, and record the decision in
the step report (section 6). Prefer completing the step autonomously over asking; escalate
only when a choice would change the scientific result or contradict the plan.

## 2. Code style

- One concern per module. Group by kind: model classes in `src/mid1/models/`, feature
  construction in `src/mid1/features/`, and so on. Do not create catch-all modules.
- Executable entry points live in `scripts/` and are named for what they do:
  `preprocess_fitness.py`, `training.py`, `ablation.py`, `variant_suggestion.py`.
  Never `step_1.py`, `run2.py`, `final_v3.py`.
- Public functions and classes carry type hints and a short docstring stating units and
  shapes. No comment that restates the line below it. No commented-out code, no TODO
  without an owner, no decorative banners.
- Names are the domain's names: `fitness_average`, `round_id`, `reference_sequence`.
  Not `data2`, `tmp_df`, `my_func`.
- Deterministic by default: every split, shuffle, initialisation and subsample takes an
  explicit seed from config.

## 3. Data handling

- Raw sequencing data is never moved, never copied and never committed; it is read in place.
  All paths resolve through `configs/paths.yaml`; no absolute path appears in any `.py` or
  `.ipynb`.
- Processed tables, features and results live inside the project directory, under `data/` and
  `results/`. `.gitignore` keeps them out of version control by directory and extension.
- Two exceptions are committed because they are the manuscript's raw material and are small:
  `results/tables/*.csv` and `results/figures/*.png`. Within `results/runs/`, each run's
  resolved config, seed, metrics table and manifest are committed; checkpoints and raw
  prediction arrays are not.
- Prefer one module over several near-empty ones. Small cross-cutting helpers belong in
  `src/mid1/utils.py`, not in a file of their own.
- Any transformation that changes row count or row order logs the before/after counts.

## 4. GPU and Modal

GPU is required only for ESM-2 embedding, pseudo-log-likelihood generation, and contrastive
model training. Everything else runs on CPU.

- Start a Modal job only when its inputs are staged and validated; CPU-side validation
  happens first and locally.
- A GPU job writes its outputs to persistent storage and exits. Do not hold a GPU open for
  interactive work, and do not leave an idle container running.
- Batch work so the GPU is saturated. A loop issuing one forward pass per item is a defect.

## 5. Compute discipline

- Choose an accelerator by measured cost per completed unit of work, including GPU, CPU, and
  memory charges, subject to the step's wall-clock ceiling. Do not choose by hourly GPU rate.
  When completed-unit costs are within 20%, choose the faster card because calendar time is the
  binding constraint. Record the measurements and arithmetic in the commit message.
- An A100 or larger accelerator requires a written justification in the commit message naming
  the measured constraint: required model VRAM, a scientifically fixed batch size, or measured
  cost-per-unit and wall-clock results. Do not choose an accelerator by reputation or guesswork.
- Keep T4 or L4 as the default candidates for light single-pass inference over a few thousand
  sequences. Training workloads must be timed as complete scientific work units because their
  throughput can scale materially with GPU capability.
- For embedding and inference jobs, reduce an implementation-only batch size before moving to a
  larger GPU. Scientific training batch sizes specified by a step plan do not change for speed.
- Measure peak host memory and CPU demand, then request the capacity the job uses. CPU and memory
  are billed alongside the GPU; round-number over-allocation is not an acceptable default.
- Run evaluation, bootstrapping, deterministic baselines, stability analyses, and table and figure
  generation locally. Modal is for work that genuinely requires its GPU.
- At most two GPU containers may run concurrently. Use both only for genuinely independent queued
  GPU work, never leave either idle between stages, and do not confuse concurrency with a lower
  cost: under per-second billing it changes wall-clock, not total accelerator-seconds.

## 6. Persist everything, not just headline metrics

For every training or evaluation run, save: per-epoch train and validation loss and metrics
as a table (not only a rendered plot), raw predictions paired with their targets and
identifiers, the resolved config, the seed, the git commit, and the wall-clock and device
used. Write these under a run directory named by timestamp and run label.

Anything that could appear in a figure or a supplementary table later must be recoverable
without re-running the job.

## 7. Step reports

Each step ends with `docs/reports/NN_<name>.md` containing: what was implemented, every
decision taken under section 1, any deviation from the plan and why, the acceptance checks
from the plan with their actual results, and anything surprising in the data.

## 8. Git

One branch per step, named `step/NN-<short-name>`. Commit in logical units with messages
that state the change, not the file list. Push for review at the end of the step; do not
merge to main yourself.
