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

All values below are pooled r3 out-of-fold variant predictions under split A. Intervals are
95% intervals from 1,000 bootstrap resamples of variants. The full metric set is in
`results/tables/benchmark_main.csv`.

| Arm | Spearman | 95% interval |
|---|---:|---:|
| 1, one-hot ridge | 0.720 | 0.700–0.739 |
| 2, one-hot + PLL + IF-LL ridge | 0.720 | 0.700–0.739 |
| 3, AAindex + PLL + IF-LL ridge | 0.715 | 0.694–0.734 |
| 4, ESM-2 mean ridge | 0.728 | 0.708–0.745 |
| 5, ESM-2 mean MLP | 0.483 | 0.454–0.511 |
| 6, ESM-2 mean random forest | 0.591 | 0.566–0.614 |
| 7, ESM-2 mean contrastive MLP | 0.685 | 0.665–0.705 |
| 8, ESM-2 residue CNN | 0.733 | 0.714–0.750 |
| 9, ESM-2 residue-delta CNN | 0.732 | 0.712–0.750 |
| 10, ESM-2 residue CT contrastive | 0.713 | 0.692–0.733 |
| additive null, covered variants | 0.694 | 0.663–0.722 |
| PLL alone | 0.004 | −0.028–0.039 |
| LigandMPNN alone | 0.067 | 0.031–0.100 |

The expected negative result occurred: the zero-shot priors do not improve one-hot ridge, and
AAindex is slightly worse. Arm 8 has the largest point estimate, but its interval overlaps both
arm 4 and arm 1. The MLP and random-forest nonlinear heads are materially worse. Arm 6 is only
the EVOLVEpro-style ESM-plus-random-forest surrogate; it does not implement EVOLVEpro's active
learning loop.

The two carry-forward models are arm 1 for the linear class and arm 4 for the learned-feature
class. The within-class intervals overlap, so the planned simplicity rule selects these ridge
models rather than treating small point-estimate differences as resolved.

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
- Residue-level arm 8 is 0.733 versus 0.728 for pooled arm 4, with overlapping intervals.
  Parent-relative residue deltas do not improve arm 8 (arm 9 is 0.732).
- Holding capacity fixed, contrastive arm 7 improves substantially over absolute arm 5
  (0.685 versus 0.483), but does not beat ridge.
- The arm-7 pair-distance sweep gives 0.582, 0.685, 0.694 and 0.689 at thresholds 3, 5, 10 and
  unlimited, respectively. At threshold 3, one test variant has no eligible training anchor
  for the secondary mean-anchor scheme; the primary parent-anchor result is reported without
  inventing a fallback.
- Removing `fitness_1` from arm 10 changes Spearman from 0.713 to 0.717. The privileged input
  does not explain its performance.
- For the secondary anchoring analysis, arm 10's mean-training-anchor Spearman is 0.751 versus
  0.713 for the specified parent anchor. Pair-level and per-anchor results are retained in
  `results/tables/contrastive_pair_metrics.csv`; the headline table continues to use the parent
  anchor as required.

Hyperparameters were selected once on the internal validation subset of fold 1 and then fixed
across all five test folds. The selected MLP configuration is 512 hidden units, dropout 0.1,
learning rate 3e-4 and weight decay 1e-4. The selected CNN uses 256 hidden units, dropout 0.1,
learning rate 1e-4 and weight decay 1e-4. The selected CT model uses the convolutional stem,
512 model dimensions, 8 heads, 1,024 feed-forward dimensions, 3 blocks, dropout 0.1, learning
rate 3e-6 and weight decay 1e-4. This small, one-fold grid is time-bounded rather than an
exhaustive architecture search.

## 4. Dataset ablation and extrapolation

All 86 sequences recurring across rounds have contradictory numeric labels. Training on pooled
r1+r2+r3 pairs was therefore restricted to within-round pairs, while evaluation remained the
same r3 out-of-fold population. Pooling does not help: arm 7 changes from 0.685 to 0.684 and arm
10 from 0.713 to 0.709. The result and recurring-sequence audit are in
`results/tables/dataset_ablation.csv` and
`results/tables/dataset_ablation_recurrent_sequences.csv`.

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
negative evidence for learned-model winner recovery. The additive lookup places MID1sc12 at
percentile 100 among the 546 candidates it can score, but it does not cover the complete
candidate set.

Training on r1+r2, arm 1 places MID1sc13 at percentile 99.57 among all 3,255 r3 candidates and
arm 4 at percentile 98.96. The additive lookup cannot score MID1sc13 because Q44L lacks a
constituent single. The fitness-free winner rows were ranked without using target labels.

### 5.2 External first-24 plate

The configured workbook was available. Only the first-24 plate has fitted rates, so 24 variants
were evaluated rather than claiming the unavailable second plate. Spearman is 0.205
(−0.220–0.573) for arm 1 and 0.165 (−0.291–0.527) for arm 4. Both intervals include zero. This
is a small, range-restricted and model-selected prospective set, so it is corroborating evidence,
not a headline accuracy estimate. The additive null is not estimable because there is no
MID1sc13-background single-mutant lookup table.

### 5.3 Additivity by mutation count

`results/tables/benchmark_by_nham.csv` reports every arm and the additive null by mature
mutation count. The selected models do not beat additivity on doubles. At higher mutation count
the additive null degrades, but the learned arms also become unstable and sample sizes shrink.
The figure reports these facts without extrapolating beyond the observed strata.

### 5.4 Epistasis capture

For the 2,065 multi-mutants with an additive expectation, residual Spearman is 0.534
(0.501–0.567) for arm 1, 0.593 (0.562–0.624) for arm 8, and 0.560 (0.526–0.592) for arm 10.
The additive null is explicitly not applicable because its predicted epistasis is zero by
construction. Arm 8 captures the most non-additive ordering of these three models, although this
does not make it the more stable or more extrapolative suggestion model.

### 5.5 Suggestion-set stability

Across CV folds, mean Jaccard overlap for top 10/top 100 is 0.592/0.655 for arm 1 and
0.494/0.649 for arm 4. Across seeds it rises to 0.927/0.951 and 0.927/0.918. The fold result is
the more cautionary one: the very top recommendation set depends materially on which variants
are held out. Held-out observed-set overlaps are reported alongside in
`results/tables/suggestion_observed_overlap.csv`.

## 6. ESM-C backbone comparison

The plan's conditional rule selected arm 4 as the best arm among 4–6 and arm 8 as the best arm
overall among 4–10. ESM-C results are reported in
`results/tables/esmc_backbone_comparison.csv` and do not trigger a full benchmark rerun.

ESM-C mean ridge reaches 0.721 (0.702–0.740), compared with 0.728 (0.708–0.745) for
ESM-2 mean ridge. ESM-C residue CNN reaches 0.702 (0.682–0.722), compared with 0.733
(0.714–0.750) for the ESM-2 residue CNN. The intervals overlap for the ridge comparison but
only narrowly for the CNN comparison; neither ESM-C substitution improves the selected ESM-2
arm. The additive null is included in the same table at 0.694 (0.663–0.722).

## 7. Decisions taken under `AGENTS.md` section 1

- Pooled contrastive pairs were constrained within `round_id`. Cross-round pairs would subtract
  labels from incompatible scales and would change the scientific target.
- Model selection uses the plan's interval-overlap simplicity rule, yielding arms 1 and 4 even
  though arm 8 has the largest benchmark point estimate.
- Threshold-3 mean-anchor output is marked unavailable for the one uncovered test variant rather
  than assigned an out-of-contract anchor.
- External validation is limited to the first-24 workbook sheet with fitted rates. No values were
  inferred for the second plate.
- Structural positions absent from 5OD1, including mature position 95 and the tag, remain explicit
  missing coverage rather than being remapped.

There were no deviations from the binding model, split, metric or label definitions.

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

The complete test suite passes: 98 tests. The only warnings are numerical warnings from
synthetic constant-input Spearman tests and RidgeCV's generalized-CV reciprocal calculation.
