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

Every feature artefact is stored as an array plus an explicit **sequence index**: a table
mapping the 100-character canonical `seq` to its row. Loaders join on sequence and assert full
coverage of the requested variants. No code anywhere may assume that two arrays share a row
order.

This is not stylistic. The inherited Rosetta features were aligned positionally against a
differently-filtered frame and were silently wrong for r2 and r3. The keying rule removes that
failure mode by construction, and it is the reason this step regenerates every feature from
scratch rather than extending the existing `.npy` files.

Each artefact carries a sidecar JSON recording: backbone and checkpoint identifier, feature
definition version, the config hash, the git commit, the number of sequences, and the sequence
index checksum.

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

## 9a. Training-set scope — decided, specified in plan 03

Recorded here because the feature layer must support it.

The contrastive label `m2 - m1` is formed within a round, so the parent term cancels exactly and
round pooling is legitimate. The absolute label carries its round's reference and pooling is not.
Therefore:

- **The primary benchmark trains every arm on r3 only.** This matters: if absolute arms saw 3255
  r3 variants while contrastive arms saw all three rounds, the headline contrastive-versus-absolute
  comparison would confound objective with training-set size. Matched data first.
- **Round pooling is a separate ablation on the contrastive arms only**, reported apart from the
  main table.
- r1-alone and r2-alone training are not run; both are small and distant from the winning pool.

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
