# Step 03 — Benchmark, ablations and in-silico validation

Binding specification. Read `AGENTS.md`, `docs/project_overview.md`,
`docs/plans/02_features_and_embeddings.md` section 9a, and
`docs/reports/02_features_review.md` first.

## Objective

Compare ten model configurations on a common footing, decompose the result into interpretable
ablations, and establish by in-silico means whether these models can propose variants with
improved fitness. The last of these is the thesis claim and the rest exist to support it.

## 0. Expectations, stated before the runs

`docs/reports/02_features_review.md` shows every zero-shot score has Spearman below 0.1 against
r3 fitness. One-hot ridge may therefore be competitive with or better than the ESM arms, and the
augmented arms may gain nothing. A benchmark in which the simplest model wins is a result, not a
failure, and must be reported as one. Do not tune toward a preferred ordering.

## 1. Splits

Use `crossfit/splits.py` where a function already exists; do not write parallel implementations.

**A. Random 5-fold, within round.** Default for all model comparison. Variants are split first;
pairs are formed only within a fold boundary, and training pairs are formed over the **union of
the four training folds**. The round parent is pinned into training in every fold and excluded
from fold assignment. Out-of-fold predictions are pooled **within a round** to give one
prediction per variant.

**B. Mutation-count extrapolation.** `mutation_count_extrapolation(df, k)` for k = 1, 2, 3: train
on variants with `nham <= k`, test on the rest.

**C. Round extrapolation.** Train on r1, test on r2. Train on r1+r2, test on r3. Rank-based
metrics only — labels are not comparable across rounds, but within-round ranking is unaffected.

Seeds fixed in config. Every split function records the variant membership of each fold so runs
are auditable and reproducible.

## 2. Arms

Primary benchmark: split A, **r3 only**, all arms on identical training data.

| # | Representation | Head | Question |
|---|---|---|---|
| 1 | one-hot | ridge | floor baseline |
| 2 | one-hot + PLL + IF-LL | ridge | does a zero-shot prior help (vs 1) |
| 3 | AAindex + PLL + IF-LL | ridge | is AAindex more than re-encoded one-hot (vs 2) |
| 4 | ESM-2 mean | ridge | does a learned representation help (vs 1) |
| 5 | ESM-2 mean | MLP | nonlinearity (vs 4, 6) |
| 6 | ESM-2 mean | random forest | nonlinearity, EVOLVEpro configuration (vs 4, 5) |
| 7 | ESM-2 mean | MLP, contrastive | **does the objective help, capacity fixed (vs 5)** |
| 8 | ESM-2 residue | CNN | residue-level vs pooled |
| 9 | ESM-2 residue delta | CNN | reference information in the representation (vs 8) |
| 10 | ESM-2 residue | CT_Contrastive | headline architecture |

Arm 6 adopts EVOLVEpro's surrogate configuration (ESM embeddings with a random-forest
regressor); it does not reproduce EVOLVEpro's active-learning loop, and the report must say so.

**Arm 7 runs without `fitness_1`.** Arm 5 has no access to measured fitness at inference, so arm 7
must not either, or the comparison measures information rather than objective. Arm 10 keeps
`fitness_1` as the as-deployed configuration and additionally reports a without-`fitness_1`
variant.

**ESM-C arm.** Re-run the best arm among 4–6 by pooled Spearman with ESM-C features. If the best
arm overall (4–10) differs, run that too. Backbone comparison only, not a full re-run.

**Reported but not trained:** PLL alone, LigandMPNN alone, and the additive null from step 01.
The additive null is the one that matters — at nham 2 it reaches Spearman 0.83 on r3, so any arm
failing to beat it on doubles has not earned its complexity.

## 3. Hyperparameters

Time-bounded and honest, not exhaustive.

- **Ridge arms:** `RidgeCV` with generalized cross-validation selects alpha on training folds
  only. This is analytic and free; there is no reason to touch the test fold.
- **Random forest:** select on out-of-bag error, also training-only.
- **Neural arms (MLP, CNN, CT_Contrastive):** a small grid of at most 6 configurations, drawn
  around the values used in the inherited notebooks. Select **once**, on fold 1, and fix across
  all five folds. Do not re-select per fold; per-fold selection on the test fold compounds
  optimism fivefold.

Record the grid, the selection and the limitation in the report.

## 4. Evaluation

**Currency is variant-level.** Absolute arms predict per variant directly. Contrastive arms are
converted by predicting the difference against the round parent, giving one value per variant;
this also sets `fitness_1 = 0` by construction, so no privileged information enters at evaluation
time. Report a second contrastive variant anchored on the mean over training anchors,
`f(v) = mean_a [ f(a) + delta(a -> v) ]`, which is lower variance.

Metrics, all computed on pooled out-of-fold predictions within a round:

| Metric | Definition |
|---|---|
| Spearman | rank correlation, predicted against observed |
| Precision (> ref) | of variants predicted above the parent, the fraction observed above it |
| Precision@k | of the top k predicted, the fraction observed above the parent; k = 10, 20, 50 |
| NDCG@k | standard, relevance = observed fitness shifted to non-negative |
| AUROC, AUPRC | positive class is observed fitness > parent |

**On the two Top-N definitions.** Use the first: of the top k predicted, the fraction with
observed fitness above the reference. The second — intersecting with "predicted above reference"
— makes the denominator model-dependent and shrinks it unpredictably, so arms become
incomparable. The question the second definition is reaching for is already answered by
Precision (> ref), which is reported separately.

**Uncertainty is bootstrapped over variants, never pairs**, 1000 resamples, reported as 95%
intervals on every headline number. A held-out r3 fold has ~650 independent measurements
regardless of how many pairs are enumerated from it.

Report pair-level Spearman and per-anchor Spearman as a secondary table, since those are the
contrastive arms' native task and are what the inherited comparison used.

## 5. Model ablations

Each is a contrast between arms already run; no extra training.

| Ablation | Arms |
|---|---|
| augmentation | 1 vs 2 |
| PLL vs IF-LL, separately and together | 2 refit with each subset |
| encoding: one-hot vs AAindex vs ESM | 2 vs 3 vs 4 |
| nonlinearity for ESM | 4 vs 5 vs 6 |
| **objective, capacity fixed** | 5 vs 7 |
| residue-level vs pooled | 4 vs 8 |
| reference in representation | 8 vs 9 |
| pair-distance threshold | arm 7 at 3, 5, 10, unlimited |

The pair-distance threshold is inherited and unjustified; it discards 13.9% of r3 pairs against a
median pair distance of 4. Four runs of one arm settle it.

Conclude by selecting two models to carry forward: the best of arms 1–3 and the best of 4–10, by
pooled Spearman with bootstrap intervals. If intervals overlap, prefer the simpler arm and say so.

## 6. Dataset ablation

For the contrastive arms 7 and 10: train on r3 only against train on r1+r2+r3 pooled. **Evaluate
both on the same pooled r3 out-of-fold test predictions**, otherwise the comparison confounds
training data with test population.

Report alongside: the number of sequences appearing in more than one round with contradictory
labels. 86 sequences recur, and step 01 found their cross-round fitness barely agrees (Spearman
0.05 for r1/r2, 0.37 for r2/r3). If pooling hurts, this quantifies one reason.

## 7. Extrapolation

On the two selected models.

- **Round:** train r1 → rank r2; train r1+r2 → rank r3. Rank metrics only.
- **Mutation count:** train `nham <= 1`, then `<= 2`, then `<= 3`; test on the remainder.

Mutation-count extrapolation is the more informative of the two for the thesis claim, because
higher-order variants are where the additive null collapses and where real improvements live.
Report performance against the additive null stratified by `nham` of the test variants.

## 8. In-silico validation of the suggestion claim

This section is the point of the chapter. Retrospective accuracy inside the observed fitness
range does not establish that a model can propose something better than what has been seen. Five
tests that bear on that claim directly, in descending order of strength.

**8.1 Winner recovery.** Train on r1 and rank every r2 candidate; report the percentile of
MID1sc12, the variant that actually won r2. Then train on r1+r2 and rank r3 candidates, reporting
MID1sc13's percentile. This is ground truth the campaign itself established, the winner was not in
the training round, and it needs no labels for the target — only its sequence. Both winners are
present as flagged fitness-free records because of the retain-and-flag decision in
`docs/reports/00_winner_retention.md`. **This is the strongest in-silico evidence available and
should lead the section.**

**8.2 External validation against the 48 measured variants.** `~/Downloads/Mid1` holds measured
esterase rates for the 24 singles and 24 multiples that were synthesised. Rank them with each
selected model and correlate against the enzyme-concentration-corrected normalised rates. This is
a genuine prospective test set, small and range-restricted because the variants were themselves
model-selected, so report it as corroboration with that caveat stated plainly rather than as a
headline correlation. Compare models on the same 48; relative ordering is informative even where
the absolute correlation is attenuated. Use the first-24 plate for now; the second 24 lack fitted
rates.

**8.3 Beating the additive null where it matters.** The additive model reaches Spearman 0.83 at
nham 2 and collapses to 0.10 at nham 6. Report every arm against the null **stratified by nham**.
A model that only matches additivity contributes nothing a lookup table could not, and the
interesting claim is specifically about high-order combinations.

**8.4 Epistasis capture.** For variants with `nham >= 2`, compute the additive expectation from
constituent singles and correlate `(predicted - additive)` against `(observed - additive)`. A
model that has merely learned additivity scores zero here regardless of its Spearman. Produce the
scatter of predicted against additive-expected as well, on three models: the best linear arm, the
best absolute ESM arm, and the best contrastive arm.

**8.5 Suggestion-set stability.** Jaccard overlap of the top-N suggested sets across the five CV
folds and across seeds, as a function of N, following the convention in the group-meeting slides.
A model whose top 100 changes completely between folds is not making a reliable recommendation
whatever its rank correlation. Report alongside the overlap between each model's top-N and the
observed top-N of the held-out data.

## 9. Execution order and compute

1. Splits and the evaluation harness, with metrics unit-tested on synthetic data.
2. Arms 1–4 and 6 on CPU. Ridge and random forest need no GPU.
3. Arms 5, 7, 8, 9, 10 on GPU in **one** Modal session; write predictions and stop.
4. Ablations, which are contrasts over stored predictions and need no retraining except the
   PLL/IF-LL subsets and the pair-distance sweep.
5. Extrapolation and section 8.
6. ESM-C arm last, once the best arm is known.

Persist per-arm, per-fold: raw predictions paired with variant identifiers and observed fitness,
per-epoch metrics for neural arms, the resolved config, the seed, the git commit, and wall-clock.
Everything in section 8 must be recomputable from stored predictions without retraining.

## 10. Acceptance checks

1. No pair spans a fold boundary; the round parent appears in training in all five folds.
2. Out-of-fold predictions cover every r3 variant exactly once.
3. Contrastive arms produce variant-level predictions under both anchoring schemes.
4. Every headline number carries a variant-level bootstrap interval.
5. Ridge and random-forest hyperparameters are selected without touching a test fold.
6. The additive null appears in every table where arms are compared.
7. Section 8 outputs are reproducible from stored predictions alone.
8. Re-running with the same seed reproduces byte-identical result tables.

## 11. Reporting

`docs/reports/03_benchmark.md`, plus `results/tables/benchmark_main.csv` as the single headline
table: one row per arm, columns for every metric with intervals. Figures: metric-versus-arm with
error bars, Jaccard-versus-N, epistasis scatter, additive-null-versus-arm stratified by nham, and
winner-recovery percentiles.

State negative results as results. If one-hot ridge wins, that is the finding.
