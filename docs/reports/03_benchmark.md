# Step 03 — Benchmark, ablations and in-silico validation

## 1. What was implemented

This step adds deterministic within-round, mutation-count and round-extrapolation splits; a
variant-level evaluation harness; all ten planned ESM-2 benchmark arms; model and dataset
ablations; the five in-silico validation analyses; and the conditional ESM-C backbone
comparison. Raw predictions, epoch histories, selected hyperparameters, resolved configs and
run manifests are retained under `results/runs/` locally and in the persistent Modal volume.
The committed result tables and figures are the compact, reviewable products of those stored
predictions.

Before benchmarking, PLL and inverse-folding deltas were redefined over construct-coordinate
differences from the parent. PLL is consequently non-zero for every tag-mutant record. The
structure does not model the four-residue tag or mature position 95, so inverse-folding scores
remain blind to tag substitutions and substitutions at mature position 95. No offset was
invented to hide those structural gaps.

## 2. Primary benchmark

The primary result is the mutation-order crossover, not the aggregate ranking. The additive
null wins at two and three mature substitutions, then loses sharply from four substitutions
onward. ESM-2 mean ridge is especially durable at high order: it remains at 0.742, 0.777 and
0.733 for `nham` 4, 5 and 6 while one-hot ridge falls to 0.440 at `nham` 6.

| Arm | `nham` 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| additive null | tautological | **0.803** | **0.729** | 0.563 | 0.389 | 0.101 |
| arm 1, one-hot ridge | 0.775 | 0.736 | 0.706 | 0.703 | 0.720 | 0.440 |
| arm 4, ESM-2 mean ridge | 0.753 | 0.692 | 0.690 | **0.742** | **0.777** | **0.733** |

The additive single-mutant value is omitted as an empirical result because it is 1.000 by
construction: the prediction for a single mutant is its own measured single-mutant value.
`results/tables/benchmark_by_nham.csv` contains all arms, counts and variant-bootstrap
intervals.

Aggregate pooled-r3 metrics are useful context but hide that crossover. All values below are
out-of-fold variant predictions under split A, with 95% intervals from 1,000 bootstrap
resamples of variants. The full metric set is in `results/tables/benchmark_main.csv`.

| Arm | Spearman | 95% interval |
|---|---:|---:|
| 1, one-hot ridge | 0.720 | 0.700–0.739 |
| 2, one-hot + PLL + IF-LL ridge | 0.720 | 0.700–0.739 |
| 3, AAindex + PLL + IF-LL ridge | 0.715 | 0.694–0.734 |
| 4, ESM-2 mean ridge | 0.728 | 0.708–0.745 |
| 5, ESM-2 mean MLP | 0.539 | 0.512–0.565 |
| 6, ESM-2 mean random forest | 0.589 | 0.565–0.612 |
| 7, ESM-2 mean contrastive MLP | 0.676 | 0.653–0.697 |
| 8, ESM-2 residue CNN | 0.747 | 0.729–0.765 |
| 9, ESM-2 residue-delta CNN | 0.750 | 0.732–0.768 |
| 10, ESM-2 residue CT contrastive | 0.755 | 0.737–0.772 |
| additive null, covered variants | 0.694 | 0.663–0.722 |
| PLL alone | 0.004 | −0.028–0.039 |
| LigandMPNN alone | 0.067 | 0.031–0.100 |

The expected negative result occurred: the zero-shot priors do not improve one-hot ridge, and
AAindex is slightly worse. Arm 10 has the largest point estimate, but its interval overlaps arm
4 at the edge; the predeclared simplicity rule therefore does not treat the difference as
resolved. The pooled MLP and random-forest nonlinear heads are materially worse. Arm 6 is only
the EVOLVEpro-style ESM-plus-random-forest surrogate; it does not implement EVOLVEpro's active
learning loop.

The model-selection rule is fixed in advance: choose the best point estimate within each class,
but when 95% variant-bootstrap intervals overlap, carry forward the simpler arm. It selects arm
1 for the linear class and arm 4 for the learned-feature class rather than treating small,
unresolved point-estimate differences as model superiority.

The additive null remains the important comparator. On the current full-length cohort, which
retains variants removed by the inherited noise filter, its r3 double-mutant Spearman is 0.803
(0.761–0.843), rather than the inherited filtered-cohort value of approximately 0.83. Arm 1
reaches 0.618 and arm 4 reaches 0.450 when trained only on singles and evaluated on doubles.
Neither earns its complexity on that test.

## 3. Model ablations

The complete ablations and the additive comparator are in
`results/tables/model_ablations.csv`.

- Augmentation is null: arm 1 and arm 2 differ by less than 0.0001 Spearman. PLL-only and
  IF-LL-only refits are likewise indistinguishable from the unaugmented ridge.
- Residue-level arm 8 is 0.747 versus 0.728 for pooled arm 4, with overlapping intervals.
  Parent-relative residue deltas do not materially improve arm 8 (arm 9 is 0.750).
- Holding capacity fixed, contrastive arm 7 improves substantially over absolute arm 5
  (0.676 versus 0.539), but does not beat ridge.
- The fold-1-only arm-7 distance sensitivity gives 0.661, 0.685, 0.695 and 0.695 at thresholds
  3, 5, 10 and unlimited, respectively. Their variant-bootstrap intervals overlap. This is a
  single-fold check, not a replacement five-fold estimate.
- The corrected fold-1-only `fitness_1` check is null: parent-anchor Spearman is 0.745 with
  the input and 0.745 without it (difference 0.0002). The input-free fit selected epoch 40 and
  stopped at the minimum-epoch floor. For context, the pre-correction five-fold values were
  0.713 with the input and 0.717 without it. Because the corrected difference is far below the
  predeclared 0.03 escalation threshold, the other four ablation folds were not run.
- For the secondary anchoring analysis, arm 10's mean-training-anchor Spearman is 0.776 versus
  0.755 for the specified parent anchor. Pair-level and per-anchor results are retained in
  `results/tables/contrastive_pair_metrics.csv`; the headline table continues to use the parent
  anchor as required.
- The motivating contrastive claim survives the converged rerun. Against arm 3 at 0.715,
  arm 10 is higher by 0.040 under parent anchoring and 0.061 under mean-training-anchor
  averaging. Before correction the corresponding results were a tie at about 0.713 under the
  parent and a 0.035 advantage (0.751 versus 0.715) under mean anchoring; the advantage grew
  rather than disappearing.

Hyperparameters were selected once on the internal validation subset of fold 1 and then fixed
across all five test folds. The selected MLP configuration is 256 hidden units, dropout 0.1,
learning rate 1e-3 and weight decay 1e-4; the newly added learning rate wins the restored-budget
grid. The selected CNN uses 256 hidden units, dropout 0.2, learning rate 1e-4 and weight decay
1e-4. The selected CT model uses the convolutional stem,
512 model dimensions, 8 heads, 1,024 feed-forward dimensions, 3 blocks, dropout 0.1, learning
rate 3e-6 and weight decay 1e-4. The linear and convolutional CT candidates ran for 158 and 131
selection epochs, respectively. This small, one-fold grid is time-bounded rather than an
exhaustive architecture search.

Selected epochs and stop reasons for the five primary folds are:

| Arm | Selected epochs, folds 1–5 | Stop reason |
|---|---|---|
| 5 | 114, 72, 118, 63, 56 | interior in all folds |
| 7 | 55, 62, 65, 51, 50 | interior in all folds |
| 8 | 45, 31, 41, 37, 46 | minimum-epoch floor in folds 2–4; interior in 1 and 5 |
| 9 | 15, 16, 9, 17, 18 | minimum-epoch floor in all folds |
| 10 | 90, 77, 122, 85, 118 | interior in all folds |

The floor label means the best checkpoint preceded epoch 50, but training continued through the
required minimum before stopping. No primary fold hit the 200-epoch ceiling. Every selected
model was then reinitialized and refitted on all four training folds for the selected epoch
count, so neural arms receive the same outer-fold training population as ridge.

The linear-stem `CTContrastive` candidate is a verbatim architectural match to the inherited
notebook: a linear stem; `d_model=256`; four attention heads; feed-forward width 1,024; three
groups of two pre-normalized transformer blocks; length-halving average pooling between groups;
a learned positional embedding over 101 positions; first-fitness concatenation at the head; and
dropout 0.1. The optimizer remains `torch.optim.Adam` with learning rate 4e-6 and weight decay
1e-4. The inherited notebook stopped on its test set, which leaks test information. This port
instead selects an epoch on a 20% reserve carved only from the training folds, then reinitializes
and refits on the complete training folds for that selected epoch count before predicting the
test fold.

## 4. Dataset ablation and extrapolation

All 86 sequences recurring across rounds have contradictory numeric labels. Training on pooled
r1+r2+r3 pairs was therefore restricted to within-round pairs, while evaluation remained the
same r3 out-of-fold population. Pooling hurts modestly: arm 7 changes from 0.676 to 0.642 and arm
10 from 0.755 to 0.744. The result and recurring-sequence audit are in
`results/tables/dataset_ablation.csv` and
`results/tables/dataset_ablation_recurrent_sequences.csv`.

Pooled arm 7 selected 46, 52, 44, 43 and 95 epochs, all interior. Pooled arm 10 selected
188, 44, 195, 118 and 131 epochs; fold 3 ran to the 200-epoch ceiling with its best checkpoint
at 195, while the other four stopped internally. A single ceiling fold is reported as a
limitation; it does not support changing the fixed schedule after the fact.

Round extrapolation is weak. Training on r1 and ranking r2 gives 0.170 for arm 1 and 0.140 for
arm 4; training on r1+r2 and ranking r3 gives 0.322 and 0.309. The additive null reaches 0.480
and 0.654 on the subsets for which all constituent singles exist. These are ranking metrics
within the target round; no cross-round label calibration was attempted.

Mutation-count extrapolation is more diagnostic. With training restricted to `nham <= 1`, arm
1 falls from 0.618 on doubles to −0.051 on the 22 six-mutant variants, while arm 4 falls from
0.450 to −0.268. The additive null falls from 0.803 on 494 covered doubles to 0.101 on 21
covered six-mutants. The high-order intervals are broad because coverage is small; no stable
advantage over additivity is established. Full strata and intervals are in
`results/tables/mutation_count_extrapolation.csv`.

## 5. In-silico validation

### 5.1 Winner recovery

This is the strongest validation and therefore leads the section. Training on r1, arm 1 places
MID1sc12 at percentile 18.6 among all 800 r2 candidates and arm 4 at percentile 35.5. This is
an expected asymmetry rather than an unexplained failure: 355 of r1's 460 variants are singles,
whereas MID1sc12 is five substitutions from MID1sc10. That training set contains little evidence
about five-way combinations, so additivity is the appropriate inductive bias. Accordingly, the
additive lookup places MID1sc12 first among the 546 candidates it can score, although it does not
cover the complete candidate set.

Training on r1+r2, arm 1 places MID1sc13 at percentile 99.57 among all 3,255 r3 candidates and
arm 4 at percentile 98.96. The additive lookup cannot score MID1sc13 because Q44L lacks a
constituent single. The fitness-free winner rows were ranked without using target labels.

### 5.2 External first-24 plate — insufficient power to confirm or refute

The configured workbook was available. Only the first-24 plate has fitted rates, so 24 variants
were evaluated rather than claiming the unavailable second plate. Spearman is 0.205
(−0.220–0.573) for arm 1 and 0.165 (−0.291–0.527) for arm 4. These intervals are too wide to
confirm or refute model performance. The set is also model-selected and range-restricted, which
further attenuates correlation. The additive null is not estimable because there is no
MID1sc13-background single-mutant lookup table.

### 5.3 Additivity by mutation count

`results/tables/benchmark_by_nham.csv` reports every arm and the additive null by mature
mutation count. The selected models do not beat additivity on doubles. At higher mutation count
the additive null degrades, but the learned arms also become unstable and sample sizes shrink.
The figure reports these facts without extrapolating beyond the observed strata.

### 5.4 Improvement over measured-single additivity

This diagnostic is named for what it measures rather than "epistasis capture." For the 2,065
multi-mutants with an additive expectation, residual Spearman is 0.534
(0.501–0.567) for arm 1, 0.593 (0.562–0.624) for arm 8, and 0.560 (0.526–0.592) for arm 10.
The additive null is explicitly not applicable because its predicted epistasis is zero by
construction. Arm 8 improves most over the noisy measured-single baseline among these three
models, although this
does not make it the more stable or more extrapolative suggestion model.

### 5.5 Suggestion-set stability

Across CV folds, mean Jaccard overlap for top 10/top 100 is 0.592/0.655 for arm 1 and
0.494/0.649 for arm 4. Across seeds it rises to 0.927/0.951 and 0.927/0.918. The fold result is
the more cautionary one: the very top recommendation set depends materially on which variants
are held out. Held-out observed-set overlaps are reported alongside in
`results/tables/suggestion_observed_overlap.csv`.

## 6. ESM-C backbone comparison

The final comparison is deliberately scoped to pooled mean embeddings, where all six
learner-by-backbone cells can be evaluated without re-embedding or another expensive
contrastive fit. Results are in `results/tables/esmc_backbone_comparison.csv`.

| Learner | ESM-2 Spearman (95% interval) | ESM-C Spearman (95% interval) |
|---|---:|---:|
| ridge | **0.728 (0.708–0.745)** | **0.721 (0.702–0.740)** |
| random forest | 0.589 (0.565–0.612) | 0.604 (0.581–0.626) |
| multilayer perceptron | 0.539 (0.512–0.565) | 0.551 (0.524–0.577) |

Ridge is strongest on each backbone. At that learner, the backbone intervals overlap and there
is no measured gain from switching to ESM-C. ESM-2 remains primary because the 48 variants
already at the bench were selected using ESM-2 representations; changing backbone would break
traceability from the benchmark to the experiment for no measured gain. We did not run an
ESM-C contrastive or convolutional arm: a contrastive fit costs roughly fifty times a pooled-
embedding fit, while this grid already answers the backbone question.

The ESM-C MLP selected 69, 80, 199, 123 and 104 epochs. Fold 3 reached the configured ceiling
with its best checkpoint at 199; the other four stopped internally. All five were refitted on
their complete outer training folds.

## 7. Decisions taken under `AGENTS.md` section 1

- Pooled contrastive pairs were constrained within `round_id`. Cross-round pairs would subtract
  labels from incompatible scales and would change the scientific target.
- Model selection uses the plan's interval-overlap simplicity rule, yielding arms 1 and 4 even
  though arm 10 has the largest benchmark point estimate.
- Neural early stopping tracks the best checkpoint from epoch 1 but cannot break until after
  epoch 50. Contrastive epochs cycle disjoint slices of one fixed per-fold pair permutation, so
  50 epochs cover every eligible pair exactly once. After epoch selection, every neural arm is
  reinitialized and fitted on all training-fold variants for the selected epoch count.
- Threshold-3 mean-anchor output is marked unavailable for the one uncovered test variant rather
  than assigned an out-of-contract anchor.
- External validation is limited to the first-24 workbook sheet with fitted rates. No values were
  inferred for the second plate.
- Structural positions absent from 5OD1, including mature position 95 and the tag, remain explicit
  missing coverage rather than being remapped.
- Corrected contrastive training takes about 62 minutes per L40S fold, versus roughly one to
  three minutes under the erroneous pre-correction step budget. Faithfully reproducing the
  inherited pair schedule, rather than the network size, is the dominant compute cost.
- The final cut stage consumed 0.864 L40S GPU-hours and an estimated $1.84 at the measured
  all-in rate (GPU plus right-sized CPU and memory). The breakdown is retained in
  `results/tables/final_gpu_costs.csv`: 0.107 GPU-hours/$0.23 for the ESM-C MLP including
  container overhead, and 0.757 GPU-hours/$1.61 for the fold-1 pair-distance and `fitness_1`
  sensitivities including overhead.
- The final `fitness_1` and pair-distance checks are explicitly fold-1-only sensitivities. The
  ESM-C comparison uses pooled-embedding learners only, as a cost-scoped backbone grid.

The primary ten-arm benchmark, splits, metrics and label definitions did not change. The final
cost cut replaced the five-fold pair-distance and `fitness_1` follow-ups with explicitly labelled
fold-1 sensitivities, and replaced the conditional ESM-C neural arm with the six-cell pooled-mean
learner grid above. These scope changes were user-authorized after the primary results were
persisted; none is presented as five-fold evidence.

## 8. Acceptance checks

1. **Fold isolation:** passed. Unit tests assert that no pair spans a fold boundary and every
   round parent is pinned into training.
2. **OOF coverage:** passed. Every neural and CPU arm covers all 3,254 non-parent r3 variants
   exactly once, plus the parent record.
3. **Contrastive anchoring:** passed. Arms 7 and 10 persist parent- and mean-training-anchor
   variant predictions; direct pair predictions are retained separately.
4. **Variant bootstrap:** passed. Every headline metric and validation correlation carries a
   1,000-resample variant-level 95% interval.
5. **Training-only selection:** passed. Ridge uses generalized CV on training rows, random forest
   uses training-only OOB selection, and neural parameters are selected only on fold-1 training
   variants.
6. **Additive comparator:** passed. It appears in every arm-comparison table, with explicit
   coverage or not-estimable status where necessary.
7. **Stored-prediction validation:** passed. Section 5 tables and figures regenerate without
   neural retraining.
8. **Determinism:** passed. Re-running the seeded table assembly produces byte-identical CSVs.

**Convergence evidence:** passed. `results/tables/neural_training_history.csv` contains 3,340
per-epoch rows covering selection and full-fold refit for every primary neural arm and fold;
`results/tables/neural_selected_epochs.csv` records every epoch and stop reason, and the five
per-arm convergence plots are under `results/figures/neural_training/`.

The integrated benchmark and suggestion-analysis suite passes: 110 tests. The only warnings are numerical warnings from
synthetic constant-input Spearman tests and RidgeCV's generalized-CV reciprocal calculation.
