# Presentable benchmark snapshot

Snapshot: **2026-12-09 18:57:35 UTC**

> Status key: **FINAL** is safe to present. **SUPERSEDED — provisional pending
> retraining** is retained for completeness but must never appear on a slide without that
> label. **PENDING** has not yet been produced.

## One-slide summary

- **FINAL — dataset:** the canonical model populations contain 460, 799 and 3,255 full-length,
  estimable variants in r1, r2 and r3. The inherited dispersion gate is disabled because it
  preferentially removes enriched variants; in r2 it would remove 50% of the top 1%.
- **FINAL — main scientific result:** measured-single additivity is strongest at two and three
  mutations, then collapses at higher order. On r3, additive Spearman is 0.803 at `nham=2`,
  0.729 at 3, 0.563 at 4, 0.389 at 5 and 0.101 at 6. ESM-2 mean ridge holds
  0.742/0.777/0.733 at `nham=4/5/6`, while one-hot ridge falls to 0.440 at six.
- **FINAL — aggregate CPU benchmark:** ESM-2 mean ridge reaches Spearman 0.728
  (95% variant-bootstrap interval 0.708–0.745; n=3,254), one-hot ridge 0.720
  (0.700–0.739; n=3,254), and the covered additive null 0.694
  (0.663–0.722; n=2,242). Their intervals overlap.
- **FINAL — top-of-ranking CPU result:** one-hot ridge has precision@50 0.88
  (0.80–0.96; n=3,254), ESM-2 mean ridge 0.84 (0.72–0.94; n=3,254), and additivity
  0.88 (0.78–0.96; n=2,242). Additivity has the strongest precision above reference:
  0.681 (0.652–0.709).
- **FINAL — winner recovery:** trained on r1+r2, one-hot and ESM-2 ridge place MID1sc13 at
  percentiles 99.57 and 98.96 among all 3,255 r3 candidates. Trained only on r1, they fail to
  recover the five-mutation MID1sc12 (18.63 and 35.50 percentile), while additivity ranks it
  first among the 546 candidates it can score.
- **FINAL — external evidence is underpowered:** on the measured first plate only, one-hot
  ridge has Spearman 0.205 (−0.220–0.573; n=24) and ESM-2 mean ridge 0.165
  (−0.291–0.527; n=24). These preliminary polyclonal, model-selected, range-restricted
  measurements cannot confirm or refute performance.
- **SUPERSEDED — provisional pending retraining:** every neural-arm number below was fitted
  with one to two orders of magnitude too few optimiser steps. It is shown only to preserve
  the complete pre-fix record.

## 1. Dataset, fitness and mutational coverage

The model dataset uses the full-length estimable population because the inherited
`fitness_std` gate removes signal in the same direction as enrichment. The counterfactual gate
would retain 424/746/3,094 variants rather than 460/799/3,255.

| Round | Canonical variants | Non-tag variants used in mature-position analyses | Observed substitutions | 95×19 coverage |
|---|---:|---:|---:|---:|
| r1 | 460 | 449 | 347/1,805 | 19.22% |
| r2 | 799 | 770 | 146/1,805 | 8.09% |
| r3 | 3,255 | 3,176 | 420/1,805 | 23.27% |

Single-mutant support is 344 variants at all 95 positions in r1, 47 variants at 40 positions
in r2, and 177 variants at 86 positions in r3. Complete measured-single additive expectations
exist for 100/104, 498/722 and 2,065/2,998 higher-order variants, respectively. The low r2
single-mutant coverage and the small r1 multi-mutant set limit positional interpretation.

Figures:

- [r1 coverage](figures/coverage_matrix_r1.png), [r2 coverage](figures/coverage_matrix_r2.png),
  [r3 coverage](figures/coverage_matrix_r3.png)
- [r1 mutation order](figures/nham_distribution_r1.png),
  [r2 mutation order](figures/nham_distribution_r2.png),
  [r3 mutation order](figures/nham_distribution_r3.png)
- [round fitness distributions](figures/fitness_distribution_by_round.png)

Source tables: [filter funnel](tables/filter_funnel.csv),
[coverage summary](tables/coverage_summary.csv), and the three 95×19 coverage matrices.

## 2. Fitness distributions and the disabled noise filter

The counterfactual dispersion filter is biased against high-fitness variants.

| Round | Kept n | Removed n | Kept mean | Removed mean | corr(fitness, `fitness_std`) | Top 1% removed |
|---|---:|---:|---:|---:|---:|---:|
| r1 | 424 | 36 | −1.570 | −1.302 | 0.120 | 20.0% |
| r2 | 746 | 53 | −0.095 | +2.375 | 0.282 | 50.0% |
| r3 | 3,094 | 161 | −0.456 | +0.362 | 0.192 | 3.0% |

The r2 removed-minus-kept mean difference is +2.47 fitness units. Because the three sorts form
a stringency gradient rather than technical replicates, high dispersion can encode genuine
steep response. `fitness_std` is retained as a reported covariate but is neither a hard gate
nor a model weight.

Figures: [r1 average fitness](figures/fitness_average_distribution_r1.png),
[r2 average fitness](figures/fitness_average_distribution_r2.png),
[r3 average fitness](figures/fitness_average_distribution_r3.png), and
[trend composition](figures/noise_filter_trend_composition.png).

## 3. Primary r3 benchmark: mutation-order crossover

All intervals are 1,000-resample variant-bootstrap 95% intervals. The additive value at
`nham=1` is tautological because the predictor is the measured single-mutant value itself.

| Model | nham 1 | nham 2 | nham 3 | nham 4 | nham 5 | nham 6 |
|---|---|---|---|---|---|---|
| **FINAL** additive null | tautological (n=177) | 0.803 [0.758, 0.839], n=494 | 0.729 [0.688, 0.767], n=769 | 0.563 [0.496, 0.621], n=592 | 0.389 [0.242, 0.533], n=187 | 0.101 [−0.416, 0.619], n=21 |
| **FINAL** arm 1, one-hot ridge | 0.775 [0.698, 0.839], n=194 | 0.736 [0.695, 0.772], n=765 | 0.706 [0.673, 0.737], n=1,245 | 0.703 [0.656, 0.746], n=798 | 0.720 [0.641, 0.789], n=223 | 0.440 [−0.030, 0.839], n=22 |
| **FINAL** arm 4, ESM-2 mean ridge | 0.753 [0.668, 0.818], n=194 | 0.692 [0.646, 0.733], n=765 | 0.690 [0.653, 0.722], n=1,245 | 0.742 [0.702, 0.779], n=798 | 0.777 [0.717, 0.823], n=223 | 0.733 [0.362, 0.913], n=22 |
| **SUPERSEDED — provisional pending retraining** arm 8, residue CNN | 0.765 [0.685, 0.832], n=194 | 0.726 [0.683, 0.763], n=765 | 0.691 [0.658, 0.721], n=1,245 | 0.742 [0.704, 0.777], n=798 | 0.754 [0.685, 0.809], n=223 | 0.465 [−0.030, 0.866], n=22 |
| **SUPERSEDED — provisional pending retraining** arm 10, CT contrastive | 0.755 [0.674, 0.820], n=194 | 0.693 [0.647, 0.733], n=765 | 0.673 [0.634, 0.707], n=1,245 | 0.743 [0.706, 0.778], n=798 | 0.725 [0.653, 0.785], n=223 | 0.450 [−0.024, 0.851], n=22 |

The robust statement is the CPU/additive crossover: additivity wins at two and three
substitutions, while learned ridge representations retain useful rank signal where additivity
collapses at four or more. The neural rows must be replaced after retraining.

Figure: [additive null versus arms by mutation count](figures/additive_null_vs_arms_by_nham.png)
(**SUPERSEDED** because it includes old neural rows).

Table: [benchmark by nham](tables/benchmark_by_nham.csv) (**SUPERSEDED mixed table; CPU and
additive rows remain valid**).

## 4. Aggregate benchmark and top-of-ranking metrics

| Arm | Status | n | Spearman [95% CI] | Precision@50 [95% CI] | Precision above reference [95% CI] |
|---|---|---:|---|---|---|
| arm 1 one-hot ridge | **FINAL** | 3,254 | 0.720 [0.700, 0.739] | 0.88 [0.80, 0.96] | 0.478 [0.460, 0.498] |
| arm 2 one-hot + PLL + IF ridge | **FINAL** | 3,254 | 0.720 [0.700, 0.739] | 0.88 [0.78, 0.96] | 0.478 [0.460, 0.498] |
| arm 3 AAindex + PLL + IF ridge | **FINAL** | 3,254 | 0.715 [0.694, 0.734] | 0.88 [0.800, 0.96] | 0.472 [0.454, 0.492] |
| arm 4 ESM-2 mean ridge | **FINAL** | 3,254 | 0.728 [0.708, 0.745] | 0.84 [0.72, 0.94] | 0.471 [0.452, 0.491] |
| arm 6 ESM-2 random forest | **FINAL** | 3,254 | 0.591 [0.566, 0.614] | 0.92 [0.82, 0.98] | 0.515 [0.494, 0.537] |
| PLL alone | **FINAL** | 3,254 | 0.004 [−0.028, 0.039] | 0.32 [0.20, 0.46] | 0.353 [0.321, 0.387] |
| LigandMPNN alone | **FINAL** | 3,254 | 0.067 [0.031, 0.100] | 0.44 [0.30, 0.58] | 0.412 [0.383, 0.442] |
| additive null, covered subset | **FINAL** | 2,242 | 0.694 [0.663, 0.722] | 0.88 [0.78, 0.96] | **0.681 [0.652, 0.709]** |
| arm 5 ESM-2 mean MLP | **SUPERSEDED — provisional pending retraining** | 3,254 | 0.483 [0.454, 0.511] | 0.90 [0.80, 0.98] | 0.441 [0.423, 0.460] |
| arm 7 contrastive MLP | **SUPERSEDED — provisional pending retraining** | 3,254 | 0.685 [0.665, 0.705] | **0.98 [0.92, 1.00]** | 0.459 [0.441, 0.478] |
| arm 8 residue CNN | **SUPERSEDED — provisional pending retraining** | 3,254 | 0.733 [0.714, 0.750] | 0.90 [0.82, 0.98] | 0.440 [0.424, 0.458] |
| arm 9 residue-delta CNN | **SUPERSEDED — provisional pending retraining** | 3,254 | 0.732 [0.712, 0.750] | 0.94 [0.86, 1.00] | 0.494 [0.475, 0.514] |
| arm 10 CT contrastive | **SUPERSEDED — provisional pending retraining** | 3,254 | 0.713 [0.692, 0.733] | 0.92 [0.84, 0.98] | 0.523 [0.503, 0.544] |

The old contrastive models rank lower globally but appear stronger at the very top; arm 7's old
precision@50 is 0.98 versus 0.84 for arm 4. That comparison is not defensible until arm 7 is
retrained. The final additive result is already strong: it is tied at precision@50 and has the
highest precision above the parent.

Figures: [aggregate Spearman](figures/benchmark_spearman_by_arm.png) and
[all benchmark metrics](figures/benchmark_metrics_by_arm.png), both **SUPERSEDED** because
they mix final CPU and invalid neural rows.

Table: [benchmark main](tables/benchmark_main.csv), also a **SUPERSEDED mixed table**.

## 5. Zero-shot baselines

These scores are parent-relative and are unaffected by the neural training budget.

| Round | PLL ESM-2 | PLL ESM-C | LigandMPNN | LigandMPNN no TS | ProteinMPNN |
|---|---:|---:|---:|---:|---:|
| r1 | 0.018 | 0.056 | 0.171 | 0.155 | 0.242 |
| r2 | 0.355 | 0.358 | 0.320 | 0.319 | 0.235 |
| r3 | 0.009 | 0.046 | 0.067 | 0.093 | 0.048 |

Values are within-round Spearman correlations with fitness; n is 460/799/3,255 parent-relative
records by round. Zero-shot signal is appreciable in r2 but weak in r1 and r3. Over all records,
primary versus no-TS LigandMPNN rankings correlate at 0.955, whereas LigandMPNN versus
ProteinMPNN correlates at 0.720.

Figures: [r1](figures/zero_shot_vs_fitness_r1.png),
[r2](figures/zero_shot_vs_fitness_r2.png), and
[r3](figures/zero_shot_vs_fitness_r3.png).

Table: [zero-shot scores](tables/zero_shot_scores.csv).

## 6. Model ablations

### 6.1 Final CPU ablations

- Adding PLL and inverse-folding to one-hot is null: arm 1 is 0.720
  [0.700, 0.739] and arm 2 is 0.720 [0.700, 0.739], both n=3,254.
- PLL-only and IF-only augmented refits are likewise unchanged:
  0.720 [0.699, 0.738] and 0.721 [0.700, 0.739], n=3,254.
- AAindex + priors gives 0.715 [0.694, 0.734], n=3,254. Its α=1000 remains
  selected after extending the ridge grid through 100,000, so this is no longer a boundary
  solution.
- ESM-2 mean ridge gives 0.728 [0.708, 0.745], versus random forest
  0.591 [0.566, 0.614], n=3,254.
- ESM-C mean ridge gives 0.721 [0.702, 0.740], versus ESM-2 mean ridge
  0.728 [0.708, 0.745], n=3,254. Their intervals overlap.

Source: [linear subset ablation](tables/model_ablation_linear_subsets.csv) and
[ESM-C comparison](tables/esmc_backbone_comparison.csv). The ESM-C table is mixed:
the mean-ridge rows are **FINAL**, while its CNN rows are **SUPERSEDED**.

### 6.2 Superseded neural ablations

Every number in this subsection is **SUPERSEDED — provisional pending retraining**.

- Capacity-fixed objective: old arm 5 MLP 0.483 [0.454, 0.511] versus old arm 7
  contrastive MLP 0.685 [0.665, 0.705], n=3,254. The comparison is invalid because
  their effective optimiser budgets differed by orders of magnitude.
- Residue versus pooled: old arm 8 CNN 0.733 [0.714, 0.750] versus final arm 4
  ridge 0.728 [0.708, 0.745], n=3,254.
- Parent-relative residues: old arm 9 0.732 [0.712, 0.750] versus old arm 8
  0.733 [0.714, 0.750], n=3,254.
- Pair-distance sweep: threshold 3 gives 0.582 [0.557, 0.606], threshold 5 gives
  0.685 [0.665, 0.705], threshold 10 gives 0.694 [0.674, 0.714], and unlimited gives
  0.689 [0.669, 0.709], all n=3,254.
- CT privileged fitness input: old arm 10 gives 0.713 [0.692, 0.733]; removing
  `fitness_1` gives 0.717 [0.697, 0.738], n=3,254.
- Contrastive anchors: old arm 7 is 0.685 [0.665, 0.705] under parent anchoring and
  0.689 [0.669, 0.710] under mean-training-anchor averaging. Old arm 10 is
  0.713 [0.692, 0.733] under parent anchoring and 0.751 [0.731, 0.769] under
  mean-anchor averaging, n=3,254. The latter reduces variance by averaging over many training
  anchors, while parent anchoring is deployment-relevant because only parent fitness is known.

Tables: [model ablations](tables/model_ablations.csv),
[pair-distance ablation](tables/pair_distance_ablation.csv),
[CT input ablation](tables/ct_fitness1_ablation.csv), and
[anchor schemes](tables/contrastive_anchor_schemes.csv), all **SUPERSEDED**.

## 7. Dataset ablation

The recurrent-sequence audit is **FINAL**: all 86 sequences recurring across rounds have
different numeric labels, so pooled contrastive pairs are constrained within round.

The pre-fix pooled neural result is **SUPERSEDED — provisional pending retraining**:
old arm 7 changes from 0.685 [0.665, 0.705] to 0.684 [0.663, 0.704], and old arm 10
from 0.713 [0.692, 0.733] to 0.709 [0.686, 0.728], n=3,254. It suggested no benefit
from pooling, but the conclusion must await the corrected fits.

Tables: [dataset ablation](tables/dataset_ablation.csv) (**SUPERSEDED**) and
[recurrent sequences](tables/dataset_ablation_recurrent_sequences.csv) (**FINAL**).

## 8. Extrapolation splits

These ridge/additive analyses are **FINAL**.

### Across rounds

| Training → target | Arm | n | Spearman [95% CI] |
|---|---|---:|---|
| r1 → r2 | one-hot ridge | 799 | 0.170 [0.101, 0.237] |
| r1 → r2 | ESM-2 mean ridge | 799 | 0.140 [0.072, 0.205] |
| r1 → r2 | additive null, covered | 498 | 0.480 [0.413, 0.552] |
| r1+r2 → r3 | one-hot ridge | 3,255 | 0.322 [0.289, 0.357] |
| r1+r2 → r3 | ESM-2 mean ridge | 3,255 | 0.309 [0.276, 0.341] |
| r1+r2 → r3 | additive null, covered | 2,065 | 0.654 [0.622, 0.684] |

### Across mutation count

Training on singles only, one-hot ridge reaches 0.618 [0.566, 0.665] on 765 doubles,
then −0.051 [−0.556, 0.505] on 22 six-mutants. ESM-2 mean ridge reaches
0.450 [0.388, 0.510] on 765 doubles and −0.268 [−0.652, 0.228] on 22 six-mutants.
The additive null reaches 0.803 [0.758, 0.839] on 494 covered doubles but only
0.101 [−0.416, 0.619] on 21 covered six-mutants. High-order intervals are broad.

Tables: [round extrapolation](tables/round_extrapolation.csv) and
[mutation-count extrapolation](tables/mutation_count_extrapolation.csv).

## 9. Winner recovery

This is the strongest in-silico validation and is **FINAL**.

| Training | Target | Arm | Candidates scored | Winner percentile |
|---|---|---|---:|---:|
| r1 | MID1sc12 in r2 | one-hot ridge | 800/800 | 18.63 |
| r1 | MID1sc12 in r2 | ESM-2 mean ridge | 800/800 | 35.50 |
| r1 | MID1sc12 in r2 | additive null | 546/799 | **100.00** |
| r1+r2 | MID1sc13 in r3 | one-hot ridge | 3,255/3,255 | **99.57** |
| r1+r2 | MID1sc13 in r3 | ESM-2 mean ridge | 3,255/3,255 | **98.96** |
| r1+r2 | MID1sc13 in r3 | additive null | 0/3,255 | not estimable; Q44L single missing |

The asymmetry matches the mutation-order result. R1 contains 355 singles among 460 variants,
while MID1sc12 is five substitutions from MID1sc10; learned models have little evidence for
five-way combinations, whereas additivity is the appropriate inductive bias. With r1+r2
training, both ridge models recover MID1sc13 in the top 0.5–1% of all r3 candidates.

Figure: [winner recovery](figures/winner_recovery_percentiles.png).

Table: [winner recovery](tables/winner_recovery.csv).

## 10. External suggested-variant validation

Only the first plate has measured rates. The analysis therefore covers 24 variants, not all 48,
and is explicitly preliminary and polyclonal.

| Arm | n | Spearman [95% CI] | Interpretation |
|---|---:|---|---|
| one-hot ridge | 24 | 0.205 [−0.220, 0.573] | insufficient power to confirm or refute |
| ESM-2 mean ridge | 24 | 0.165 [−0.291, 0.527] | insufficient power to confirm or refute |
| additive null | 0 | not estimable | no MID1sc13-background single-mutant lookup |

The set is model-selected and range-restricted, which attenuates correlation. The missing
second plate and future monoclonal measurements are required before a biological conclusion.

Figure: [external first-24 validation](figures/external_validation_first24.png).

Tables: [metrics](tables/external_validation_metrics.csv),
[predictions](tables/external_validation_predictions.csv), and
[candidates](tables/external_validation_candidates.csv).

## 11. Suggestion stability

This analysis uses the two final ridge models and is **FINAL**. Across CV folds, mean Jaccard
overlap for top 10/top 100 is 0.592/0.655 for one-hot ridge and 0.494/0.649 for ESM-2 mean
ridge (10 fold-pairs; n=3,255 candidates). Across seeds it is 0.927/0.951 and 0.927/0.918.
The fold result is the cautionary one: the very top recommendations depend materially on the
held-out variants.

Figure: [suggestion stability](figures/suggestion_stability.png).

Tables: [stability](tables/suggestion_stability.csv) and
[observed-set overlap](tables/suggestion_observed_overlap.csv).

## 12. What was running and what it will revise

Completed before the external shutdown:

- CPU arms, expanded ridge grid, linear-prior subsets, round extrapolation and
  mutation-count extrapolation. Arm 3 remained at α=1000, now an interior solution.
- Corrected hyperparameter selection and all five folds for arms 5, 7, 8 and 9; raw fold
  predictions and histories are persisted, but no combined table was generated before the
  interruption.
- The corrected ESM-C residue CNN run, all five folds, persisted separately.
- Pair-distance threshold 3, plus the first threshold-10 fold.
- Pooled-round arm 7 folds 0 and 1.

Not completed:

- corrected arm 10 primary folds;
- the rest of the pair-distance sweep;
- CT without `fitness_1`;
- the rest of the pooled-round ablation;
- final table assembly, neural histories/plots, validation regeneration and report update.

**Executing now: none.** Modal disabled workspace
`ac-rauG6W2fRtKvN13FuBRzvD` at 18:29 UTC and terminated all three active containers. The jobs
were not stopped by this workflow. Completed remote artefacts remain on persistent storage and
the training code resumes complete folds. A local backup is under the ignored
`results/runs/modal_interrupted_backup_20261209/` directory.

After the workspace is re-enabled, the remaining wall-clock estimate is approximately
**8–12 hours**, dominated by corrected CT folds, followed by local table regeneration and
checks. The corrected outputs will replace every item marked **SUPERSEDED** and create the
**PENDING** top-ranking, selected-epoch and convergence artefacts.
