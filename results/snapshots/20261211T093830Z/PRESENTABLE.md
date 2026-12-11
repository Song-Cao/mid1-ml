# Presentable final benchmark snapshot

Snapshot: **2026-12-11 09:38:30 UTC**

All results in this snapshot are **FINAL**. Neural rows use the corrected optimiser-step
schedule. Pair-distance and `fitness_1` results are explicitly labelled fold-1-only
sensitivity checks, not five-fold estimates.

## One-slide summary

- The canonical datasets contain 460, 799 and 3,255 full-length estimable variants in r1,
  r2 and r3. The inherited dispersion gate remains disabled because it preferentially
  removes enriched variants.
- On r3, arm 10 has the largest aggregate point estimate: Spearman 0.755
  (95% variant-bootstrap interval 0.737–0.772; n=3,254). Its interval overlaps the simpler
  ESM-2 mean ridge at 0.728 (0.708–0.745), so the predeclared simplicity rule continues to
  carry one-hot ridge and ESM-2 mean ridge forward.
- The central scientific result is the mutation-order crossover. Measured-single additivity
  is strongest at two and three substitutions, then collapses; ESM-2 mean ridge remains at
  0.742/0.777/0.733 for `nham` 4/5/6.
- Corrected arm 10 retains a contrastive advantage over arm 3: +0.040 under parent anchoring
  and +0.061 under mean-training-anchor averaging. The advantage survived and grew after
  fixing the optimiser-step budget.
- Winner recovery is asymmetric: learned models do not recover five-mutation MID1sc12 from
  mostly-single r1 training, but place MID1sc13 at percentiles 99.57 and 98.96 after r1+r2
  training.
- External first-plate validation remains underpowered: Spearman 0.205
  (−0.220–0.573; n=24) for one-hot ridge and 0.165 (−0.291–0.527; n=24) for ESM-2 mean ridge.
- In the 48-suggestion property analysis, the reconstructed selection rule recovers 45/48.
  Selected singles are more ESM-2-plausible than mutability-matched controls, but there is no
  evidence that they are less stable.

## 1. Primary r3 benchmark

All intervals use 1,000 bootstrap resamples over variants.

| Arm | Spearman | 95% interval | n | Precision@50 |
|---|---:|---:|---:|---:|
| 1, one-hot ridge | 0.720 | 0.700–0.739 | 3,254 | 0.88 |
| 2, one-hot + PLL + IF ridge | 0.720 | 0.700–0.739 | 3,254 | 0.88 |
| 3, AAindex + PLL + IF ridge | 0.715 | 0.694–0.734 | 3,254 | 0.88 |
| 4, ESM-2 mean ridge | 0.728 | 0.708–0.745 | 3,254 | 0.84 |
| 5, ESM-2 mean MLP | 0.539 | 0.512–0.565 | 3,254 | 0.92 |
| 6, ESM-2 mean random forest | 0.589 | 0.565–0.612 | 3,254 | 0.92 |
| 7, ESM-2 mean contrastive MLP | 0.676 | 0.653–0.697 | 3,254 | 0.96 |
| 8, ESM-2 residue CNN | 0.747 | 0.729–0.765 | 3,254 | 0.90 |
| 9, ESM-2 residue-delta CNN | 0.750 | 0.732–0.768 | 3,254 | 0.90 |
| 10, ESM-2 residue CT contrastive | **0.755** | **0.737–0.772** | 3,254 | 0.94 |
| additive null, covered subset | 0.694 | 0.663–0.722 | 2,242 | 0.88 |
| PLL alone | 0.004 | −0.028–0.039 | 3,254 | 0.32 |
| LigandMPNN alone | 0.067 | 0.031–0.100 | 3,254 | 0.44 |

Source: [benchmark table](tables/benchmark_main.csv),
[top-ranking table](tables/benchmark_top_ranking.csv),
[Spearman figure](figures/benchmark_spearman_by_arm.png), and
[all-metric figure](figures/benchmark_metrics_by_arm.png).

## 2. Mutation-order crossover and extrapolation

| Model | `nham=2` | `nham=3` | `nham=4` | `nham=5` | `nham=6` |
|---|---:|---:|---:|---:|---:|
| additive null | **0.803** | **0.729** | 0.563 | 0.389 | 0.101 |
| one-hot ridge | 0.736 | 0.706 | 0.703 | 0.720 | 0.440 |
| ESM-2 mean ridge | 0.692 | 0.690 | **0.742** | **0.777** | **0.733** |

Additivity at `nham=1` is tautological and is not treated as an empirical result. When models
are trained on singles only, one-hot ridge reaches 0.618 on doubles and −0.051 on the 22
six-mutants; ESM-2 mean ridge reaches 0.450 and −0.268. The high-order intervals are broad.

Round extrapolation is also weak: r1→r2 Spearman is 0.170/0.140 for one-hot/ESM-2 ridge;
r1+r2→r3 is 0.322/0.309. The additive null reaches 0.480 and 0.654 on covered subsets.

Sources: [by mutation count](tables/benchmark_by_nham.csv),
[mutation-count extrapolation](tables/mutation_count_extrapolation.csv),
[round extrapolation](tables/round_extrapolation.csv), and
[crossover figure](figures/additive_null_vs_arms_by_nham.png).

## 3. Model ablations

- PLL and inverse-folding augmentation is null: arms 1 and 2 differ by less than 0.0001.
- Residue arm 8 is 0.747 versus pooled ridge arm 4 at 0.728; intervals overlap.
- Parent-relative residue deltas are also unresolved: arm 9 is 0.750 versus arm 8 at 0.747.
- Holding pooled-head capacity fixed, contrastive arm 7 improves over absolute arm 5
  (0.676 versus 0.539) but does not beat ridge.
- Arm 10 is 0.755 under parent anchoring and 0.776 under mean-training-anchor averaging.
- Fold-1-only pair-distance sensitivity is 0.661/0.685/0.695/0.695 at thresholds
  3/5/10/unlimited; intervals overlap.
- Fold-1-only `fitness_1` sensitivity is null: parent-anchor Spearman is 0.74477 with versus
  0.74494 without. This is far below the 0.03 threshold for running four more folds.

Sources: [model ablations](tables/model_ablations.csv),
[anchor schemes](tables/contrastive_anchor_schemes.csv),
[pair distance](tables/pair_distance_ablation.csv), and
[`fitness_1` check](tables/ct_fitness1_ablation.csv).

## 4. Convergence and training parity

All neural arms were refitted from initialization on each complete outer training fold after
epoch selection. They therefore no longer train on only 80% of the population seen by ridge.

| Arm | Selected epochs, folds 1–5 | Termination evidence |
|---|---|---|
| 5 | 114, 72, 118, 63, 56 | interior in every fold |
| 7 | 55, 62, 65, 51, 50 | interior in every fold |
| 8 | 45, 31, 41, 37, 46 | floor in folds 2–4; interior otherwise |
| 9 | 15, 16, 9, 17, 18 | minimum-epoch floor in every fold |
| 10 | 90, 77, 122, 85, 118 | interior in every fold |

No primary fold hit the 200-epoch ceiling. The floor label means the best checkpoint preceded
epoch 50, but training continued through the required minimum. The ESM-C MLP selected
69/80/199/123/104 epochs; fold 3 reached the ceiling and the limitation is explicit.

Sources: [selected epochs](tables/neural_selected_epochs.csv),
[per-epoch history](tables/neural_training_history.csv), and
[convergence figures](figures/neural_training/).

## 5. Dataset ablation and ESM-C backbone grid

Pooling r1+r2+r3 hurts modestly while preserving within-round contrastive pairs: arm 7 changes
from 0.676 to 0.642 and arm 10 from 0.755 to 0.744. All 86 recurring sequences have different
numeric labels across rounds, so cross-round pairs were not constructed.

| Pooled-mean learner | ESM-2 | ESM-C |
|---|---:|---:|
| ridge | **0.728 (0.708–0.745)** | **0.721 (0.702–0.740)** |
| random forest | 0.589 (0.565–0.612) | 0.604 (0.581–0.626) |
| multilayer perceptron | 0.539 (0.512–0.565) | 0.551 (0.524–0.577) |

Ridge is strongest on both backbones; at that learner the intervals overlap. ESM-2 remains
primary because the 48 bench variants were selected with ESM-2 representations. ESM-C
contrastive and convolutional arms were deliberately not run: the pooled grid answers the
backbone question at a fraction of the cost.

Sources: [dataset ablation](tables/dataset_ablation.csv),
[recurring sequences](tables/dataset_ablation_recurrent_sequences.csv), and
[backbone grid](tables/esmc_backbone_comparison.csv).

## 6. Winner recovery, external validation, and stability

| Training | Winner | One-hot percentile | ESM-2 ridge percentile | Additive result |
|---|---|---:|---:|---|
| r1 → r2 | MID1sc12 | 18.63 | 35.50 | first among 546 covered candidates |
| r1+r2 → r3 | MID1sc13 | **99.57** | **98.96** | not estimable; Q44L single missing |

The r1 failure is consistent with training on 355 singles while MID1sc12 is five mutations
from MID1sc10. On the preliminary first-24 polyclonal plate, correlations are 0.205
(−0.220–0.573) and 0.165 (−0.291–0.527). The intervals are too wide to confirm or refute
performance.

Fold-to-fold top-10 Jaccard is 0.592 for one-hot ridge and 0.494 for ESM-2 mean ridge;
seed-to-seed top-10 Jaccard is 0.927 for both. Fold composition therefore matters more than
initialization at the top of the ranking.

Sources: [winner recovery](tables/winner_recovery.csv),
[external validation](tables/external_validation_metrics.csv),
[stability](tables/suggestion_stability.csv), and
[winner figure](figures/winner_recovery_percentiles.png).

## 7. Suggested-variant property analysis

The recalled selection rule recovers 45/48 suggestions (93.8% recall) but nominates 88 variants
in total (51.1% precision). The unexplained singles are `D95R`, `F14Y`, and `Q58L`.

Among singles, ESM-2 PLL is the only property different from a mutability-matched control after
correction: Cliff's delta 0.608 (0.316–0.830), BH-adjusted p=0.0042, n=24 versus 24. There is
no evidence of reduced stability: ThermoMPNN delta −0.104 (−0.422–0.217), adjusted p=0.799,
n=23 versus 23.

Among selected multi-mutants, 5OD1 LigandMPNN compatibility is lower than in the non-selected
shared candidate space: delta −0.677 (−0.863 to −0.478), adjusted p=1.5e−5, n=23 versus 69.
This is inverse-folding compatibility, not direct stability. No first-plate property
association survives panel correction. Mature position 95 is absent from 5OD1, so every
structure-derived property for a D95 variant is `NaN`, never zero.

Sources: [selection summary](tables/suggestions/selection_rule_summary.csv),
[property contrasts](tables/suggestions/property_contrasts.csv), and figures
[A](figures/suggestions/A_single_property_distributions.png),
[B](figures/suggestions/B_matched_control_forest.png),
[C1](figures/suggestions/C1_single_selection_groups.png),
[C2](figures/suggestions/C2_multi_selection_groups.png),
[D1](figures/suggestions/D1_single_preliminary_activity.png),
[D2](figures/suggestions/D2_multi_preliminary_activity.png),
[E1](figures/suggestions/E1_single_model_rank_properties.png), and
[E2](figures/suggestions/E2_multi_model_rank_properties.png).

## 8. Compute, provenance, and scope

Corrected contrastive training takes about 62 minutes per L40S fold, compared with roughly
one to three minutes under the erroneous pre-correction step budget. The inherited pair
schedule, not network size alone, drives the cost.

The final cut stage consumed 0.864 L40S GPU-hours and an estimated $1.84 at the measured
all-in GPU+CPU+memory rate. Of this, the ESM-C MLP used 0.107 GPU-hours/$0.23 and the
pair-distance plus `fitness_1` checks used 0.757 GPU-hours/$1.61, including container overhead.
See [GPU cost breakdown](tables/final_gpu_costs.csv) and
[stage timings](tables/benchmark_stage_timings.csv).

The integrated benchmark and suggestion-property suite passes **110 tests**. The manifest
records every copied table and figure, its modification time, producer, and final status.
