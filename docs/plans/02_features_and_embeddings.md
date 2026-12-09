# Step 02 — Features and embeddings

Binding specification. Read `AGENTS.md` and `docs/project_overview.md` first. The benchmark
itself is plan 03; this step only builds and validates the feature layer.

## Objective

Produce every representation the benchmark consumes, keyed so that positional misalignment is
impossible, reproducible from raw inputs, and computed on GPU only where GPU is required.

Model dataset for this step: the full-length estimable variants, **460 / 799 / 3255**, plus the
four reference constructs. The noise filter is disabled (`noise_filter.apply: false`); see
`docs/reports/01d_noise_filter_review.md`.

## 1. The keying rule

No code anywhere may assume that two arrays share a row order. Every feature artefact is stored
with an explicit key table, and loaders join on that key and assert full coverage.

**Features fall into two classes with different keys**, because the dataset contains sequences
that recur across rounds under different parents. Of the 4514 estimable records, 4428 are unique
sequences: 86 appear under more than one round parent, and 82 of those carry a different mutation
set in each round. That count is exactly the cross-round overlap measured in step 01
(r1∩r2 = 48, r2∩r3 = 37, r1∩r3 = 1).

| Class | Features | Key | Rows |
|---|---|---|---|
| parent-independent | `onehot`, `aaindex`, `esm*_mean`, `esm*_residue` | `seq` | 4428 |
| parent-relative | `esm*_residue_delta`, `esm*_mutpool`, `pll_*`, `if_loglik` | `(seq, parent)` | 4514 |

Parent-relative features are not functions of the sequence alone: the delta subtracts the
parent's representation, `mutpool` pools over positions that are mutated *relative to the
parent*, and both likelihood scores are parent-referenced. Keying them by `seq` alone would
silently collapse 86 records onto 43 rows and assign one round's features to the other.

Key on the parent **identifier** rather than the round, and store the parent sequence alongside
for provenance. Round and parent coincide within the dataset, but variant suggestion enumerates
mutants of MID1sc13 that belong to no round, and those still need parent-relative features. Keying
on parent generalises to that case; keying on round does not.

Assert at load time that every requested `(seq, parent)` pair resolves, and that the
parent-independent and parent-relative tables agree on the sequence set they share.

**The parent key is not the contrastive pairing.** These are separate layers and they do not
interact:

- the contrastive *dataset* is `(seq_A, seq_B)` with label `f(B) - f(A)`, built all-versus-all
  within a split; nothing about that changes;
- the parent key describes where *single-sequence* features live, for the four features whose
  definition references the round parent.

Contrastive arms read only from the `seq`-keyed store — the inherited `CNN_Contrastive` takes
raw `esm_residue` for both members and forms `emb2 - emb1` inside the model — so they never
touch the parent-keyed artefacts. The only arm that needs them is `esm_residue_delta_conv`,
an absolute model whose representation happens to be delta-versus-parent, plus the two
likelihood scalars wherever they are used.

Computing a delta relative to `seq_A` per pair is not an option and should not be attempted: it
would materialise a 101 x 1280 array for each of roughly five million pairs, and it is
unnecessary because the model differences internally.

Each artefact carries a sidecar JSON recording: backbone and checkpoint identifier, feature
definition version, key class, config hash, git commit, row count, and key-table checksum.

This is not stylistic. The inherited Rosetta features were aligned positionally against a
differently-filtered frame and were silently wrong for r2 and r3. The keying rule removes that
failure mode by construction, and it is why this step regenerates every feature rather than
extending the existing `.npy` files.

## 2. Features to build

All sequences are the **99-aa construct** (`MAGS` included, stop codon stripped), per
`docs/project_overview.md` section 2. Mutation-indexed operations use mature numbering through
`numbering.py` and nothing else.

| Feature | Shape per variant | Notes |
|---|---|---|
| `onehot` | 99 × 20 = 1980 | flattened; positional |
| `aaindex` | 99 × 19 = 1881 | existing PCA-19 descriptor table |
| `esm2_mean` | 1280 | ESM-2 650M, mean over residue tokens |
| `esm2_residue` | 101 × 1280 | includes BOS/EOS |
| `esm2_residue_delta` | 101 × 1280 | residue representation minus the round parent's |
| `esmc_mean` / `esmc_residue` / `esmc_residue_delta` | 1152-dim equivalents | ESM-C, via `crossfit.esmc` |
| `pll_esm2`, `pll_esmc` | 1 | masked-marginal log-likelihood, parent-relative |
| `if_loglik` | 1 | inverse-folding log-likelihood against 5OD1 |
| `ddg_thermompnn` | 1 | optional stability covariate |

`esm_mutpool` (pooling over mutated positions only) is also required, to match the IRED arm
`esm_mutpool_ridge`. It uses mature-to-construct index conversion and must assert the +4 offset.

**Rosetta features are removed.** Delete the code path, drop `Rosetta_emb` from every config,
and retire the alignment defect from `docs/project_overview.md` section 8. The three
`mid1_mutations_*_energies_*.csv` inputs become untraced and are not referenced again.

## 3. Scaling

**Store every feature unscaled.** `crossfit/representations.py` applies no data-dependent
scaler to embeddings — the only standardised object is the frozen Georgiev 20 x 19 descriptor
table, which is a property of the table, not a fitted transform. Matching that is both the
IRED-consistent and the conventional choice, and the ridge and tree arms need no scaling at all.

Where an arm does need scaling, the scaler belongs to the **experiment, not to the feature
artefact**. Fit it inside the model pipeline, on the training folds of that arm only:

- an r3-only arm fits on r3 training folds;
- a round-pooled arm fits on pooled training folds;
- under cross-validation the fit happens per fold, so the test fold never enters the transform.

Do not fit a scaler once over the whole dataset and bake it into the stored array. Doing so
would mean an r3-only arm had been normalised using r1 and r2 statistics, which silently
contaminates the very ablation that asks whether pooling rounds helps. Equally, do not fit per
round and persist that, because a pooled arm would then receive three differently scaled inputs.
Both failure modes disappear once scaling is a pipeline step rather than a stored property.

Prefer standardisation to min-max where a scaler is used; L2 penalties are scale-dependent and
min-max is sensitive to the outliers that this dataset deliberately retains.

## 4. Pseudo-log-likelihood: batching without changing the definition

The current implementation runs one forward pass per masked position per sequence — roughly
450000 single-sequence passes per backbone over this dataset. Batch it: for each variant,
construct the set of singly-masked copies and evaluate them in batches sized to the device.

The mathematical definition does not change. The score remains the sum over mutated positions
of the masked log-probability of the observed residue, minus the same quantity for that round's
parent.

**Required check:** on a random sample of at least 20 variants, the batched implementation must
reproduce the unbatched implementation to within 1e-5. Ship this as a test, not a one-off.

## 5. Structural scoring

`MID1sc10`, the round-1 parent, has an experimental structure: **PDB 5OD1**, the engineered
metalloesterase MID1sc10 with a phosphonate transition-state analogue bound, 1.34 Å (Studer et
al., Science 2018). No structure prediction is required.

Preparation, in this order:

1. Fetch 5OD1, select the relevant chain, and retain the zinc. Record the exact selection.
2. **Establish and assert the mapping between PDB residue numbering and our mature 1..95
   numbering.** Do not assume they coincide. This is the same class of hazard as the `MAGS`
   offset and gets the same treatment: an explicit mapping function plus a test that every
   mature position resolves to a modelled residue, with any gaps reported rather than silently
   skipped.
3. Score each variant sequence against that fixed backbone with **LigandMPNN**, which conditions
   on the metal — MID1 is a di-zinc site and ligand-blind scoring would discard the feature that
   matters most. Report plain ProteinMPNN alongside it as a sensitivity check.
4. Emit `if_loglik` as the log-likelihood of the variant sequence minus that of the round parent,
   so the score is parent-relative and directly comparable to `pll`.

Optionally compute ThermoMPNN ΔΔG; the IRED application already uses it as a stability oracle,
so the dependency exists.

Expect that this may not help. On FLIP2's IRED task, structure-aware likelihood scored 0.029
Spearman against 0.141 for ESM2 and 0.193 for ridge on one-hot. A negative result here is a
publishable answer to the question "does structural information contribute", and must not be
tuned away.

## 6. Scope: regenerate, do not extend

Compute every feature for all 4514 variants and the four references, for both backbones. Do not
reuse the existing `ESM_emb_{round}.npy`, `AAindex_emb_{round}.npy` or `PLL_{round}.npy` and do
not merge newly computed rows into them. Those arrays carry the per-round scaler defect and are
indexed positionally against a retired frame; extending them means aligning two differently
ordered arrays, which is the failure this step exists to prevent. The saving would be about 250
sequences out of 4514.

The feature builders must be callable on **arbitrary sequences**, not only on the dataset, because
variant suggestion will enumerate 1805 point mutants plus recombinations that are not in any
table. Design the interface accordingly: sequences in, keyed features out.

## 7. Compute and Modal

GPU is required only for ESM-2 and ESM-C forward passes, PLL, and LigandMPNN. Everything else —
one-hot, AAindex, joins, validation — runs on CPU locally and runs first.

Estimated GPU work: embeddings for 4514 sequences × 2 backbones, PLL at 99 masked positions per
sequence × 4514 × 2 backbones batched, and inverse-folding scoring of 4514 sequences against one
backbone. This is well under an hour on a single modern GPU. Stage inputs, validate on CPU,
start the GPU job, write artefacts to persistent storage, stop the container. Do not hold a GPU
open for interactive work.

## 8. Outputs

- `data/features/{feature}_{backbone}.npy` with `data/features/{feature}_{backbone}.index.parquet`
- `data/features/manifest.json` — sidecars for every artefact
- `results/tables/feature_summary.csv` — per feature: dimensionality, sequences covered,
  missing count, basic distribution statistics
- `results/tables/zero_shot_scores.csv` — `pll_esm2`, `pll_esmc`, `if_loglik`, `ddg_thermompnn`
  per variant, with the parent-relative convention stated
- `results/figures/zero_shot_vs_fitness_{round}.png` — each zero-shot score against
  `fitness_average`, with Spearman. This is the first evidence of whether the structural feature
  carries signal, and it costs nothing once the scores exist.

## 9. Acceptance checks

1. Every feature array joins to the canonical variant tables on `seq` with 100% coverage and no
   positional assumptions anywhere in the loading code.
2. Batched PLL matches unbatched PLL to 1e-5 on at least 20 sampled variants.
3. The PDB-to-mature numbering map is asserted, and every mature position 1..95 resolves to a
   modelled residue in 5OD1 or is explicitly reported as a gap.
4. `esm_mutpool` asserts the +4 construct offset through `numbering.py`.
5. No scaler is fit per round anywhere; the fitted transform is persisted and reloadable.
6. Feature builders produce identical output for a sequence whether it arrives from the dataset
   or as a free-standing string.
7. No reference to Rosetta features remains in code or config.
8. Re-running with the same config and seed reproduces byte-identical artefacts.

## 9a. Training-set scope and splitting — decided, specified in plan 03

Recorded here because the feature layer must support it.

**Variants are split first; pairs are formed only within a fold.** Training pairs come from the
pooled training folds, test pairs from the held-out fold alone, and no pair ever spans the
boundary. The inherited pipeline already does this correctly and the property must survive the
move to 5-fold cross-validation.

**Pairs for a training iteration are formed over the union of the training folds**, not within
each fold separately. All four folds are training data, so pairs among them leak nothing;
concatenating per-fold pair sets would discard roughly three quarters of the available training
pairs for no benefit.

**Uncertainty is bootstrapped over variants, never over pairs.** A held-out r3 fold of roughly
650 variants yields on the order of 100000 pairs but still only 650 independent measurements.
Pair-level intervals would be far too narrow.

**The round parent is pinned to the training set in every fold.** It is excluded from fold
assignment entirely. Its label is 0 by definition rather than a measurement, so there is nothing
to leak and nothing meaningful to predict — but if it were allowed into a test fold, that fold's
training pairs would contain no parent-anchored pair at all, which silently breaks parent-anchored
evaluation in one fold out of five and shows up only as unexplained fold-to-fold variance.

**Evaluation currency is variant-level.** Absolute arms predict per variant; contrastive arms are
converted to per-variant scores by predicting the difference against the round parent, so every
arm produces one value per variant and the headline table compares like with like. Anchoring at
the parent also sets `fitness_1 = f(parent) = 0` by construction — known a priori rather than
measured — so the contrastive arms' privileged-information advantage disappears at evaluation
time, independently of the training-time ablation. Report per-anchor Spearman as a secondary
table, since that is the contrastive model's native task and is what the inherited comparison
used.

**The pair-distance filter is an inherited and unjustified hyperparameter.** The current rule
keeps pairs at Hamming distance 1 to 5 between members. Measured on the estimable full-length
variants, it discards 13.9% of r3 pairs and 25.4% of r2 pairs, against a median r3 pair distance
of 4 — it cuts near the middle of the distribution rather than trimming a tail. Nothing in the
inherited code motivates the value. Run a cheap ablation on one contrastive arm at thresholds of
3, 5, 10 and unlimited, and either justify 5 or replace it.

Distance to the parent is `nham`, so parent-anchored pairs fall inside the filter for 99.3% of r3
variants (24 lie at nham 6 or 7) and 92.9% of r2. Report the excluded variants separately rather
than dropping them silently. Both evaluation schemes therefore operate within distance 5, and the
benchmark makes no claim about long-range comparisons; say so in the methods.

The contrastive label `m2 - m1` is formed within a round, so the parent term cancels exactly and
round pooling is legitimate. The absolute label carries its round's reference and pooling is not.
Therefore:

- **The primary benchmark trains every arm on r3 only.** This matters: if absolute arms saw 3255
  r3 variants while contrastive arms saw all three rounds, the headline contrastive-versus-absolute
  comparison would confound objective with training-set size. Matched data first.
- **Round pooling is a separate ablation on the contrastive arms only**, reported apart from the
  main table.
- r1-alone and r2-alone training are not run; both are small and distant from the winning pool.

A further consequence of the 86 recurring sequences: in any round-pooled training set the same
input sequence appears twice with **different labels**, and step 01 showed those labels barely
agree (Spearman 0.05 for r1/r2, 0.37 for r2/r3). Pooling therefore injects directly contradictory
targets, over and above the scale mismatch. This is an additional argument for the r3-only primary
benchmark, and the count of contradicting duplicates should be reported in the pooling ablation
rather than left implicit.

**`fitness_1` must be ablatable.** The contrastive input currently appends the measured fitness of
the first variant, which is ground truth unavailable to the absolute arms. The clean objective
comparison — arm 5 against arm 6 — therefore requires arm 6 to run **without** `fitness_1`.
`CT_Contrastive` keeps it as the as-deployed configuration, with a without-`fitness_1` variant
reported alongside. Features must expose `fitness_1` as an optional channel, not a baked-in column.

Pooled contrastive runs additionally need a without-`fitness_1` arm for a second reason: the label
is reference-invariant but `fitness_1` is not, so pooling rounds mismatches that feature's scale
even when the label is clean.

## 10. Deferred

Recorded here so it is not lost: this dataset has a natural **round-wise active-learning**
structure — train on r1, rank r2's variants, then train on r1+r2 and rank r3's. That is much
closer to the setting EVOLVEpro targets than a random split. Run it on one or two selected arms
after the main benchmark, not across all ten.

Two things make it feasible despite cross-round label incomparability. Evaluating by **rank**
within the test round is scale-invariant, so absolute arms can be assessed this way even though
they could not be trained on pooled labels. And because the round winners are now retained as
flagged fitness-free records, the sharpest version needs no labels at all: train on r1, rank every
r2 candidate including MID1sc12, and report the percentile at which the variant that actually won
that round appears. That is a direct retrospective test of the suggestion pipeline and it is only
possible because of the retain-and-flag decision in `docs/reports/00_winner_retention.md`.
