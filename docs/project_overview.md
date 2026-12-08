# MID1sc13 directed evolution: sequence-to-fitness modelling

## 1. System and campaign

MID1 is a de novo designed, zinc-mediated metalloesterase assembled from helix-turn-helix
fragments. The single-chain variant MID1sc10 is the starting point for three successive
rounds of laboratory evolution carried out in the Hollfelder lab:

| Round | Parent (reference) | Winner | Diversification |
|---|---|---|---|
| 1 | MID1sc10 | MID1sc11 | mutagenesis + shuffling |
| 2 | MID1sc11 | MID1sc12 | mutagenesis + shuffling |
| 3 | MID1sc12 | MID1sc13 | mutagenesis + shuffling |

Each round is screened by droplet sorting at **three increasing activity thresholds**
(sorts 1, 2, 3). A variant's fitness is an enrichment score computed per sort relative to
that round's parent, and the three sorts give three semi-independent estimates from which a
mean (`fitness_average`) and a dispersion (`fitness_std`) are derived. The mean is the
regression target; the dispersion is a noise filter.

Two consequences follow from this design and both matter throughout:

- **Fitness is reference-relative.** `fitness_average` is defined against the parent of its
  own round, so the parent scores exactly 0 by construction and scores are not directly
  comparable between rounds. See section 5.
- **Sorts are a stringency series, not replicates.** Agreement across sorts is a
  consistency signal, not a measurement replicate in the statistical sense.

## 2. Sequence conventions

This is the single most error-prone part of the project. Fix it once and assert it everywhere.

The four reference sequences in `Mid1_reference_seqs.fasta` are **95 aa**. The expressed
construct carries a four-residue N-terminal remainder `MAGS`, probably a vestige of a PelB
signal sequence, giving a **99 aa** protein. Sequences in the variant tables are **100
characters**: 99 aa plus a `*` stop codon.

| Purpose | Convention |
|---|---|
| Mutation numbering, all reporting, all figures | 1-based on the **95 aa** mature sequence; `MAGS` is excluded |
| Embeddings and any sequence model input | the **full 99 aa** construct, `MAGS` included, `*` stripped |

The offset between the two is therefore **+4**: mutation position `p` corresponds to index
`p + 4` (1-based) in the construct, and to column `p + 4` in any per-residue feature matrix.
Mutations are named against the **round's own parent**, which is why `E6Q` is valid for
rounds 2–3 but not round 1.

This was verified rather than assumed: all 32 distinct point mutations in the 48-variant
validation panel match MID1sc13 under the untagged convention (32/32) and none match under
the tagged convention (0/32).

**Hard rule for variant suggestion:** enumeration runs over the 95 mature positions only.
The tag is never mutated. The inherited SingleRR suggestion output violates this (see section
7) and must not be reproduced.

Rationale for keeping `MAGS` in embeddings: a peptide fed to a protein language model should
begin at the initiator methionine. Rationale for excluding it from numbering: the residues
are a cloning artifact and should not enter any structural or mechanistic conclusion.

## 2a. The evolutionary trajectory

Computed from the reference sequences, in mature numbering. This is the backbone of the
dataset-characterisation figures and it cross-validates the numbering convention: the
cumulative set below reproduces the motif list reported independently in the 2025-07-31 group
meeting.

| Transition | Mutations vs own parent | Cumulative vs MID1sc10 |
|---|---|---|
| sc10 → sc11 | Q6K, Y59N, N82K | Q6K, Y59N, N82K |
| sc11 → sc12 | G1D, K6E, Q43R | G1D, Q6E, Q43R, Y59N, N82K |
| sc12 → sc13 | Q32K, R43Q, Q44L, S80T | G1D, Q6E, Q32K, Q44L, Y59N, S80T, N82K |

**The MID1sc13 motif set is 7 mutations at positions 1, 6, 32, 44, 59, 80, 82.**

Two positions were revisited rather than fixed once:

- position 6: Q → K (round 1) → E (round 2), a second substitution at the same site;
- position 43: Q → R (round 2) → Q (round 3), a complete reversion, so sc13 carries the
  ancestral residue.

These are the two mutations described in the group meeting as "later removed". Position 43
therefore belongs in any motif analysis as a transient, even though it is absent from the
final cumulative set.

## 3. Scientific goals

1. **Characterise the dataset.** Mutational coverage, fitness distributions and noise
   structure, cross-sort consistency, positional mutability, and mutation combinability —
   including which positions and motifs the campaign actually exploited.
2. **Benchmark and ablate sequence-to-fitness methods.** This is a multi-method benchmark,
   not a two-model comparison. It spans the regularised linear model on interpretable
   features, the four contrastive architectures on protein language model embeddings, and a
   set of established baselines from the wider fitness-prediction literature (the CROSSFIT
   benchmark selection; the specific method list is to be fixed when the benchmark step is
   planned). Conditions must isolate representation, capacity, training objective and
   training data from one another, and every method is additionally compared against the
   additive null model derived in step 1.
3. **Analyse model-guided suggestions.** Rank quality, calibration, overlap with positions
   identified by rational analysis, epistasis behaviour of suggested higher-order mutants,
   and agreement with the wet-lab validation of 48 suggested variants.

## 4. Pipeline

| Stage | Purpose | Status |
|---|---|---|
| 1 | Read merging, mutation calling, multi-sort fitness and noise estimation | code exists, schema drifted |
| 2 | Mutability, combinability and epistasis statistics | code exists, **currently non-runnable** |
| 3 | Noise filtering, feature construction, single and paired dataset assembly | code exists in notebooks |
| 4 | Model training: regularised linear and four contrastive architectures | code exists in notebooks |
| 5 | Model comparison: per-anchor rank correlation, top-N overlap | code exists in notebooks |
| 6 | Variant suggestion: exhaustive point mutants, then recombination | code exists, outputs published |
| 7 | Wet-lab validation of 48 suggested variants | data exists, not yet connected |

Known funnel, from the 2025-07-31 group meeting and reproduced independently for the
length filter:

| | R1 | R2 | R3 |
|---|---|---|---|
| Total variants | 1306636 | 1721640 | 1556801 |
| After read prefilter | 480821 | 655052 | 797106 |
| With input count | 57242 | 104606 | 334864 |
| With count in sort 1 | 2117 | 6930 | 10700 |
| With count in sort 2 | 748 | 3382 | 4697 |
| With count in sort 3 | 531 | 1170 | 3457 |
| Full construct length | 460 | 799 | 3255 |
| Would pass legacy noise filter (not applied) | 424 | 746 | 3094 |
| Inherited train / test variants (no longer apply) | 318 / 106 | 558 / 188 | 2319 / 775 |

The effective sample size for generalisation is the **variant** count in the final rows,
not the pair count. The current round-3 model population contains 3255 estimable variants;
expanding these into millions of pairs does not create additional independent measurements.
Uncertainty must therefore be estimated by bootstrapping over variants, never over pairs.

## 4a. Provenance of prior results

The 2025-07-31 group meeting deck mixes work by several people. **A slide carrying a
photograph of a person attributes that slide's results to that person**, who may have used
different methods, different filtering or a different schema version.

Photographs appear on slides **2, 3, 10, 11 and 21**. Slides 10 and 11 are the "Downstream
analysis & rational engineering" pair, which is the source of the motif and combinability
claims later summarised as text on slide 33.

The rule for this repository: **where a result of ours disagrees with a photo-attributed
slide, ours stands.** This is not a conflict to reconcile and not evidence that either is
wrong — the methods differ. Record the discrepancy, cite our own table, and move on. Do not
tune an analysis to reproduce a photo-attributed figure, and do not cite one as validation.

Slides without a photograph are this project's own prior work and may be reused directly,
subject to the regeneration list in section 7.

## 5. Cross-round comparability

Fitness is not transferable across rounds, and the naive remedy does not work. Measured on
the full-length variants:

- Sequences shared between rounds are few and disagree: r1∩r2 = 48 variants
  (Spearman 0.05), r2∩r3 = 37 (Spearman 0.37), r1∩r3 = 1.
- The reference ladder is internally inconsistent. `f_1(sc10) = 0` and
  `f_2(sc10) = −1.74`; `f_2(sc11) = 0` and `f_3(sc11) = −3.01`; but `f_1(sc12) = −0.11`,
  which places the round-2 winner at parity with the round-1 parent despite two rounds of
  improvement between them.

No single monotone transform reconciles these. The round-specific sort thresholds make each
round's fitness a different censored functional of activity, so cross-round alignment is an
open question in its own right, not a preprocessing step. Treat it as such.

Cross-**sort** consistency, by contrast, is usable but weaker than first assumed, and the
pattern matters. Measured Spearman correlations between sorts (step 01c):

| | sorts 1–2 | sorts 2–3 | sorts 1–3 |
|---|---|---|---|
| r1 | 0.786 | 0.826 | 0.663 |
| r2 | 0.841 | 0.773 | 0.670 |
| r3 | 0.633 | 0.703 | 0.506 |

Adjacent sorts agree well, the extremes agree moderately, and r3 — the largest round, and the
one the models are trained on — is weakest throughout. This is the signature of a **stringency
gradient rather than replicate measurements**. The mean over sorts remains a reasonable
summary, but the three values are not exchangeable, and `fitness_std` therefore measures both
measurement noise and genuine stringency-dependent behaviour. A variant that performs well at
low stringency and poorly at high stringency carries a large dispersion for biological
reasons, and the noise filter removes it. See `docs/reports/01c_statistics_review.md`.

State the two findings together: multi-sort fitness is internally coherent within a round
along a stringency gradient, and incomparable between rounds.

What is already reference-invariant: the **pairwise** label `m₂ − m₁` formed within a round
cancels the parent term exactly. Cross-round comparability therefore affects the absolute
single-variant model, the `fitness_1` input feature, and any pooling of rounds — but it does
**not** affect the pairwise label, which must not be "corrected".

## 6. Repository layout

Modules are grouped so that related code sits together; single-purpose helper files are
merged rather than scattered.

```
mid1-ml/
  AGENTS.md
  README.md
  pyproject.toml
  .gitignore
  configs/
    paths.yaml              environment roots
    data.yaml               filters, thresholds, split and seed settings
    models/                 one config per architecture
  src/mid1/
    utils.py                path resolution, config loading, seeding, run manifests, IO
    schema.py               canonical columns, dtypes, validators, legacy adapters
    numbering.py            MAGS offset, mutation parsing, consistency assertions
    fitness.py              read merging, mutation calling, multi-sort fitness, curve fits
    filters.py              the filter cascade and its instrumentation
    variant_stats.py        mutability, combinability, epistasis, coverage, additivity
    features/
      descriptors.py        AAindex PCA, Rosetta energies
      language_model.py     ESM-2 embeddings and pseudo-log-likelihood
    datasets.py             splits, single and paired dataset assembly
    models/                 one architecture per file
    training.py             loop, metrics, run persistence
    suggestion.py           enumeration, scoring, recombination
  scripts/
    preprocess_fitness.py   statistics.py        build_features.py
    build_datasets.py       training.py          ablation.py
    model_comparison.py     variant_suggestion.py
  data/
    processed/              canonical variant tables
    features/               embeddings, PLL, descriptor matrices
  results/
    tables/                 result tables, committed
    figures/                figures, committed
    runs/                   per-run checkpoints, predictions, metrics
  docs/
    project_overview.md
    plans/                  NN_<name>.md, binding specifications
    reports/                NN_<name>.md, what was actually done
  tests/
```

Everything lives inside the project directory; `.gitignore` does the work of keeping data out
of version control. The rule is by extension and by directory, not by hand:

- ignored: `data/`, `results/runs/`, and `*.npy *.pt *.pth *.pkl *.RData` anywhere;
- committed: `results/tables/*.csv` and `results/figures/*.png`, which are small and are the
  manuscript's raw material;
- within `results/runs/`, each run's resolved config, seed, metrics table and manifest are
  small enough to commit and are allowlisted; checkpoints and raw prediction arrays are not.

Raw and intermediate sequencing data stay where they are, outside the project, and are
reached through `configs/paths.yaml`. Nothing large is ever moved or copied.

## 7. Known defects in the inherited code

Carried here so they are fixed deliberately rather than rediscovered. Each is addressed by a
specific step plan.

**Blocking**

- Column schema drift. `combinability.py` and `negative_epistasis.py` read `fitness average`
  and `fitness std`; the current variant tables emit `fitness_average` and `fitness_std`;
  the surviving combinability output uses DiMSum-native names (`aa_seq`, `Nham_aa`,
  `fitness s1`). The statistics layer cannot run as committed.
- `combinability.py` writes `'Variant_data_combinability_Mid1_{rd}.csv'` without an f-string
  prefix, so all rounds overwrite one literally named file.

**Correctness**

- The fitness estimator and the legacy `fitness_std` noise gate fail in the same direction
  against strongly enriched variants for the same structural reason. Strong enrichment can
  produce both an undefined low-stringency denominator and a steep across-sort response;
  the former makes aggregate fitness inestimable and the latter raises `fitness_std`. The
  noise gate is therefore implemented for auditability but disabled in configuration.

- Rosetta feature rows are aligned to the variant table **positionally**, with a round filter
  whose sort key is hardcoded to `^r1_(\d+)$`. For r2 and r3 the extraction yields all-NaN
  and the fallback is a lexicographic sort of the index strings, so rows do not correspond to
  the variant order. The feature is unused in the headline results (`use_rosetta=False`) but
  the path is live.
- The suggestion enumerations differ between models. `mid13sc_point_mut_results_ct.csv` has
  1806 rows over 95 positions, which is correct. `mid13sc_point_mut_results_rr.csv` has 1882
  rows over 96 positions **including a position 0**, i.e. it enumerated into the `MAGS` tag.
  Any top-N overlap computed between the two models compares mismatched candidate sets.
- The paired inference set is built by appending to accumulator lists that were not reset
  after the train/test loop, so it contains the test pairs twice.
- Model selection uses the test split in both training notebooks; there is no validation
  split. Reported test metrics are optimistically biased.
- Two different `CT_Contrastive` definitions exist: the training notebook uses a linear stem
  with `d_model=256`, while the suggestion notebook uses a `ConvStem1D` with `d_model=512`,
  matching the group-meeting slides. Which produced the published numbers must be resolved.

**Efficiency**

- Pseudo-log-likelihood generation issues one forward pass per masked position per sequence:
  roughly 342000 single-sequence passes for round 3 alone. Batching is required; the
  mathematical definition is not to change.

**Reproducibility**

- `df.sample(frac=1)` without a seed sets the train/test split; torch, numpy and `random`
  seeds are never set.
- ESM embeddings are MinMax-scaled with a scaler fit independently per round, then the rounds
  are concatenated and fed to one model.
- `train_frac=50` selects a **contiguous** block of batches per epoch from an array that was
  concatenated round by round and never globally shuffled. Round 1 supplies 100730 of 5029464
  training pairs, almost exactly 1/50, so early epochs train on a single round at a time.
  This, not fitness scale, is the likely cause of the loss-curve discontinuity attributed to
  "introduction of earlier round data".

## 8. Deferred items

Recorded so they are not lost between steps. Each becomes part of a later plan.

| Item | Belongs to |
|---|---|
| Train on r1+r2+r3 pooled versus r3 only, as an explicit ablation, to test whether earlier rounds help at all once batching is fixed | training step |
| Global shuffling of the pooled pair arrays, replacing contiguous per-epoch block selection | training step |
| Cross-round fitness alignment, if the step 1 diagnostics justify attempting one | its own plan |
| Resolve which `CT_Contrastive` definition produced the published results, then make it canonical | model porting step |
| Fix the suggestion enumeration to 95 mature positions and regenerate both models' outputs | suggestion step |
| Fix the duplicated test pairs in the paired inference set | dataset step |
| Introduce a validation split so model selection stops using the test set | training step |
| Batch pseudo-log-likelihood generation, definition unchanged | feature step |
| Fix Rosetta row alignment by joining on sequence rather than position | feature step |
| Specify the CROSSFIT baseline method list | benchmark step |
| Connect the 48-variant wet-lab validation to the suggestion rankings | validation step |
