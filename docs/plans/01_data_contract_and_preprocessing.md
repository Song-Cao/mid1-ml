# Step 01 — Data contract, fitness preprocessing, and variant statistics

Binding specification. Read `AGENTS.md` and `docs/project_overview.md` first.

## Objective

Establish the foundation every later step depends on: a canonical data schema, an asserted
sequence-numbering convention, a reproducible fitness preprocessing pipeline, and a repaired
variant-statistics layer. Produce the dataset characterisation needed for the first results
section of the manuscript.

Out of scope: embeddings, models, training, suggestion. Cross-round fitness alignment is
explicitly deferred — this step produces only the evidence needed to design it (section 5).

## 1. Repository foundation

Create the skeleton in `docs/project_overview.md` section 6. Three modules are load-bearing
and are specified here rather than left to implementation.

**`src/mid1/schema.py`** — the canonical contract. One frozen definition of the variant
table, with column names, dtypes, units and a `validate(df)` that raises on violation. The
canonical names are the underscore forms already emitted by the current preprocessing:

```
seq              str    100 chars: 99 aa construct + '*'
wt               bool   is this the round's reference
count_input      int
count_sort{1,2,3} int   read counts in sorts 1-3 (stringency increasing)
mutations        str    comma-separated, e.g. "G50A,F91C", mature-sequence numbering
nham             int    number of amino-acid substitutions vs the round reference
fitness_sort{1,2,3} float  per-sort enrichment score, reference-relative
fitness_average  float  mean over the three sorts; the regression target
fitness_std      float  dispersion over the three sorts; the noise filter
round_id         str    "r1" | "r2" | "r3"   <- new, add it
fitness_estimable bool  False when the enrichment ratio is undefined (see report 00)
tag_substitutions int   substitutions inside the 4-residue MAGS tag, 0..4
```

No lower-bound, pseudocount or proxy fitness column exists.
`docs/reports/00_winner_retention.md` shows that no sort-internal ratio recovers a usable
value and that a comparable-looking column would be actively misleading.

### Tag mutants

Some full-length variants carry a substitution inside the `MAGS` tag: 11 rows in r1, 29 in r2
and 79 in r3, each with exactly one tag substitution. The inherited pipeline **drops these
substitutions silently** — such a variant is recorded with `nham = 0` and an empty `mutations`
field, that is, filed as wild type despite differing from the reference. In r1 that produces
11 rows claiming to be the parent with fitness between −2.44 and −5.54, while the true parent
is 0 by construction.

Neither excluding nor silently absorbing them is acceptable. Excluding discards 119 real
measurements and breaks the inherited counts; absorbing them breaks the correspondence between
`seq` and `mutations` that the schema asserts, and lets two different sequences share one
mutation string.

**Decision: retain and flag**, the same pattern used for the winners.

- `seq` validity no longer requires the `MAGS` prefix. A canonical sequence is 100 characters,
  terminating in `*`, with the first 99 all standard amino acids.
- `tag_substitutions` counts differences from `MAGS` across construct positions 1–4.
- `mutations` and `nham` stay **mature-only**, as in the inherited pipeline, so the mature
  numbering convention is never violated and no mutation is written at a position that has no
  mature coordinate.
- The `wt` invariant becomes `wt == (nham == 0 and tag_substitutions == 0)`, which removes the
  false wild-type rows.
- Default handling downstream: tag mutants are **included** in model training, because they
  are real sequences with real measurements and the embedding sees the full construct; they
  are **excluded** from every mature-numbered positional analysis — mutability, combinability,
  epistasis, coverage — because a tag position has no mature coordinate and including them
  would double-count mature mutation sets. Each analysis states which convention it used.

This restores the inherited counts exactly: 460 / 799 / 3255 after the length filter and
424 / 746 / 3094 after the noise filter.

One observation to quantify rather than assume: all 11 r1 tag mutants sampled carry negative
fitness. If tag substitutions are systematically deleterious, the PelB remnant is not inert and
that is worth a sentence in the dataset characterisation. Report the fitness distribution of
tag mutants against non-tag mutants per round, and draw no conclusion beyond what it shows.

### Estimability

`fitness_estimable` is **True only when all three sorts are defined**. Where it is False,
`fitness_average` and `fitness_std` are `NaN` and stay `NaN`; the per-sort columns retain
whatever the estimator defined, because the filter cascade and the cross-sort consistency
table are both computed from that per-sort pattern. The guarantee this preserves is the one
that matters: no unreliable *aggregate* fitness reaches any analysis.

Provide an adapter for the two legacy schemas (DiMSum-native `aa_seq`/`Nham_aa`/`fitness s1`,
and the space-separated `fitness average`) so historical files can be read, normalised and
compared. Do not propagate either legacy form forward.

**`src/mid1/numbering.py`** — the `MAGS` convention from `docs/project_overview.md` section 2.
Required functions: convert between mature (95 aa, 1-based, reporting) and construct (99 aa,
embeddings) coordinates; parse and format mutation strings; apply a mutation set to a
reference; and `assert_mutation_consistent(mutation, reference_name)` which verifies the
wild-type letter against the named reference and raises otherwise. Every code path that maps
a mutation to a sequence index or a per-residue feature column must go through this module.
Unit-test it against all 32 mutations in the validation panel: 32/32 must pass under mature
numbering and 0/32 under construct numbering.

**`src/mid1/utils.py`** + **`configs/paths.yaml`** — resolve `raw`, `processed`, `features`
and `results` roots by environment (`local`, `colab`, `modal`), detected at import. Raw and
intermediate sequencing data stay in the OneDrive `Mid1` folder and are read in place;
`processed/`, `features/` and `results/` live inside the project directory with `.gitignore`
keeping data out of version control, per `docs/project_overview.md` section 6. Nothing large
is moved or copied. `utils.py` also holds config loading, seeding and the run-manifest
helpers, so these small concerns stay in one module rather than four.

## 2. Fitness preprocessing

Port `fitness_cal.py` to `src/mid1/fitness.py`, with the cascade in `src/mid1/filters.py` and `scripts/preprocess_fitness.py` as the
entry point, taking `--round {r1,r2,r3}` or `--all`. Preserve the existing scientific
definitions exactly: nucleotide-to-amino-acid translation, mutation calling against the
round reference, the three-sort fitness and dispersion, the trend classification, and the
curve fitting across sorts. This is a port and a cleanup, not a redesign.

Instrument the filter cascade. Every filter emits `(round, filter_name, n_in, n_out,
n_removed)` to one tidy table, giving `results/tables/filter_funnel.csv` with one row per
round per filter and the cascade in order:

1. read prefilter, 2. `fitness_sort1` estimable, 3. `fitness_sort1` and `2` estimable,
4. all three estimable, 5. full construct length, 6. noise filter on `fitness_std`.

Note the naming: stages 2–4 are **fitness definedness**, not read-count thresholds. This was
established in `docs/reports/00_winner_retention.md` by reconstructing the funnel exactly, and
it is the reason the round 1 and round 2 winners were absent. The table must distinguish
*dropped for lack of read evidence* from *dropped for inestimable fitness* — different
failures, and only the second is recoverable.

The funnel must reproduce the known values in `docs/project_overview.md` section 4. Stages
6 and 7 are currently applied downstream in `data_construct.ipynb`; move them here so the
cascade is in one place, and have the ML dataset step consume the filtered output.

The noise filter is `fitness_std < Q3 + 1.0 × IQR`, computed per round. Keep the coefficient
in `configs/data.yaml`.

**Required outputs**

- `data/processed/variant_data_{round}.csv` — post-filter, canonical schema, `round_id` set.
- `data/processed/variant_data_unfiltered_{round}.csv` — **post-length-filter,
  pre-noise-filter**, for the before/after noise plots. The canonical schema applies to this
  file, so every row is a full 99-aa construct with a single terminal stop. QC figures that
  need pre-length-filter rows — the sequence-length histogram and the stop-codon fitness
  distribution — are generated inside `preprocess_fitness.py` from the in-memory merged frame
  before canonicalisation, and no table of nonsense variants is written. This keeps the
  canonical contract strict rather than admitting internal stop codons into it.
- `results/tables/filter_funnel.csv`
- `results/figures/fitness_average_distribution_{round}.png` — overlaid before and after the
  noise filter, in one panel per round.
- `results/figures/fitness_std_distribution_{round}.png` — with the Q3 + IQR cutoff drawn
  as a vertical line and annotated with its value and the count removed.
- `results/tables/reference_and_winner_tracking.csv` — see below.
- The existing QC figures, retained but written to `results/figures/qc/`: cross-sort
  correlations, sequence-length histogram, stop-codon and proline fitness histograms,
  fitness-trend distribution, and the per-sort curve fits.

**Reference and winner tracking.** For each of MID1sc10–13, report presence or absence in
every round's table at **every stage of the cascade**, with `fitness_average`,
`fitness_std` and `nham` where present. Preliminary analysis of the current post-sort-3
tables shows each round's own parent present with fitness exactly 0 as expected, and:

- MID1sc13 present in r3 with `fitness_average = +8.666`, the maximum of that round;
- **MID1sc11 absent from r1 and MID1sc12 absent from r2** — that is, the round-1 and round-2
  winners do not appear in the filtered data of the round that selected them.

**Both the round reference and the round winner must be present in that round's final
dataset.** This question has been resolved ahead of this step; see
`docs/reports/00_winner_retention.md`. Implement the outcome:

- carry every variant with read evidence in any sort into `data/processed/`, with raw counts
  and `fitness_estimable`; nothing is silently dropped;
- leave `fitness_average` and `fitness_std` as `NaN` where all three sorts are not defined,
  while retaining any defined per-sort values; add no lower bound, pseudocount or proxy score;
- training, evaluation, statistics and every figure with a fitness axis select on
  `fitness_estimable == True`, so no model behaviour or reported metric changes relative to
  the inherited pipeline;
- assert in code that each round's parent is present with `fitness_average == 0` and
  `nham == 0`, that each round's winner is present in that round's final dataset, and that
  every non-estimable row carries `NaN` in both aggregate fitness columns.

Expected result: MID1sc11 and MID1sc12 become present in r1 and r2 respectively as
fitness-free flagged records, where previously they were absent entirely. They remain excluded
from every fitness-based computation.

## 3. Variant statistics

Port to `src/mid1/variant_stats.py` with `scripts/statistics.py` as the entry point. All statistics are computed on the
post-filter variants from section 2.

Repair `combinability.py` and `negative_epistasis.py` against the canonical schema — this is
the blocking defect. Preserve the existing definitions:

- expected additive fitness `F_exp = Σ F_obs(mut)` over constituent single mutants, with
  `std_exp = sqrt(Σ std²)`;
- *combinable* when `F_obs > std_obs` **and** `F_obs − F_exp > −std_exp`;
- positional combinability score: count-weighted participation in combinable higher-order
  variants;
- positional mutability score: median single-mutant fitness at that position;
- epistasis score `f_obs − Σ F_obs(singles)`.

Replace the hardcoded mutation list in `negative_epistasis.py` with a config-driven one, and
fix the missing f-string so each round writes its own file.

**Required outputs**

- `results/figures/mutability_{round}.png`, `results/figures/combinability_{round}.png`
- `results/tables/positional_scores_{round}.csv` — one row per position with mutability
  score, combinability score, number of single mutants observed, number of higher-order
  variants participated in. One table instead of three pickles.
- `results/tables/combinability_variants_{round}.csv` — per variant: observed fitness,
  expected additive fitness, both dispersions, combinable flag.
**Epistasis outputs.** Two tables, because two different questions are being asked.

`results/tables/epistasis_variants_{round}.csv` — one row per multi-mutant variant:
constituent mutations, `nham`, observed `fitness_average` and `fitness_std`, expected
additive fitness and its propagated dispersion, the epistasis score
`f_obs − Σ F_obs(singles)`, and `NaN` in the score where any constituent single mutant was
not observed in that round. Include a column recording which constituent was missing, so the
coverage limitation is visible rather than hidden behind a null.

`results/tables/epistasis_motif_matrix_{round}.csv` — a **95 × 7** matrix. Rows are mature
positions; columns are the seven MID1sc13 motif mutations (G1D, Q6E, Q32K, Q44L, Y59N, S80T,
N82K; see `docs/project_overview.md` section 2a). Each cell summarises how mutations at that
position behave in the presence of that motif mutation: the number of variants carrying both,
the median epistasis score among them, and the combinable fraction. Emit it in long form
(`position, motif, n_variants, median_epistasis, combinable_fraction`) and pivot for display,
rather than storing a wide table of tuples.

Add position 43 as an eighth column, flagged as transient. It was introduced in round 2 as
Q43R and reverted in round 3 as R43Q, so it is absent from the final motif set but is part of
the trajectory and is reported as a motif in the group meeting.

This matrix is the direct answer to "what else combines with the current best variant", and
it is what connects the statistics layer to the suggestion step.

Per-mutation epistasis histograms are retained under `results/figures/epistasis/`.

**Winner and top-variant analysis.** Report, with mature-sequence numbering throughout:

- the cumulative mutation set of each winner **relative to MID1sc10**, not to its own round
  parent, by composing the sc10→sc11→sc12→sc13 differences. The expected result is in
  `docs/project_overview.md` section 2a and the computation must reproduce it exactly,
  including the two revisited positions (6 and 43) and the full reversion at 43. Write
  `results/tables/trajectory.csv` with one row per transition and per cumulative set, and a
  trajectory figure keyed to mature numbering.
- residues mutated more than once among the top 20 variants by `fitness_average`, per round.
- the top-decile positions by mutability and by combinability.
- the overlap between these sets, as a table and as a set-overlap figure. The group-meeting
  deck identifies candidate motifs — key positions in winners at 1, 6, 32, 43, 44, 59, 80,
  82 and combinable positions at 6, 19, 45, 50, 80, 82, 89, 91 — which this analysis should
  either reproduce from the filtered data or contradict. Either outcome is reportable; do not
  tune the analysis to match the slides.

**Mutational coverage and mutation-order distribution.** Neither is currently computed, and
both are needed before any claim about where a model interpolates versus extrapolates.

Per round:

- the 95 × 19 observed-substitution matrix, as
  `results/figures/coverage_matrix_{round}.png` and `results/tables/coverage_matrix_{round}.csv`;
- overall coverage fraction and per-position coverage, in `results/tables/coverage_summary.csv`;
- the **distribution of `nham`**, i.e. how many variants carry 1, 2, 3, … substitutions, as
  `results/figures/nham_distribution_{round}.png` and a column in the coverage summary. Report
  it both before and after the noise filter, since the filter may act unevenly across
  mutation order. This distribution governs what the combinability and additivity analyses
  can support: both depend on single mutants being observed, so the single-mutant count per
  round is the binding constraint and must be stated alongside them.

**Additivity baseline.** The deck describes the winner's trajectory as highly additive. Make
that quantitative, because additive prediction from single-mutant fitness is the null model
any sequence-to-fitness method must beat. Per round, regress observed multi-mutant fitness on
the summed single-mutant fitness of its constituents and report slope, intercept, R² and
Spearman, stratified by `nham`. Output `results/tables/additivity_baseline.csv` and a
scatter figure per round. Carry these numbers forward as the baseline in the model comparison
step.

## 4. Provenance

Write `data/processed/manifest.json` recording, per raw input: absolute path, size, modification
time, SHA-256 of the first and last 1 MB plus total length (full hashing of the 650–860 MB
DiMSum files is unnecessary), and the row count read. Record the git commit and the resolved
config. Later steps assert against this manifest so that silent upstream changes are caught.

## 5. Cross-round comparability: diagnostics only

Produce the evidence; do not implement an alignment. The naive approach of estimating a global
affine map from shared variants has already been tested against the current data and does not
hold up:

- shared full-length sequences between rounds are few and disagree — r1∩r2 = 48
  (Spearman 0.05), r2∩r3 = 37 (Spearman 0.37), r1∩r3 = 1;
- the reference ladder is internally inconsistent, with `f_1(sc12) = −0.11` placing the
  round-2 winner at parity with the round-1 parent.

Required deliverables:

- `results/tables/cross_round_shared_variants.csv` — every shared sequence with its fitness,
  dispersion and `nham` in each round it appears in.
- `results/figures/cross_round_shared_scatter.png` — pairwise, with error bars from
  `fitness_std`, and an errors-in-variables (Deming) fit rather than OLS, since both axes are
  noisy and OLS attenuates the slope. Report the slope with a confidence interval and state
  plainly whether it is distinguishable from the identity.
- `results/tables/cross_round_reference_ladder.csv` — the four references' fitness in every
  round, with the implied pairwise offsets and the inconsistency made explicit.
- `results/figures/fitness_distribution_by_round.png` — the three distributions overlaid, to
  show how much of the apparent discrepancy is scale and how much is shape.

**Cross-sort consistency is the positive counterpart and belongs in the same results
section.** Within a round, the three stringency sorts agree well, which is what justifies the
mean as a target and the dispersion as a noise estimate. Quantify it rather than only
plotting it: per round, report pairwise Spearman and Pearson between `fitness_sort1`,
`fitness_sort2` and `fitness_sort3`, with confidence intervals, in
`results/tables/cross_sort_consistency.csv`. The existing correlation figures are reusable as
they stand; regenerate them only so they carry the canonical column names.

The shared-variant correlations and the reference-ladder table are **standing results**, not
scratch diagnostics. They are the evidence for the claim that multi-sort fitness is
internally coherent within a round and incomparable between rounds, and they will be cited
as such. Write them to `results/tables/` and keep them stable.

Then stop and report. The alignment method, if one is justified, gets its own plan.

One correction to carry forward: the loss-curve discontinuity attributed in the deck to
"introduction of earlier round data" is most likely a batching artifact rather than a
fitness-scale artifact. The contrastive training loop selects a *contiguous* block of batches
per epoch from an array concatenated round by round and never globally shuffled, and round 1
contributes 100730 of 5029464 training pairs — almost exactly the 1/50 selected per epoch. So
early epochs train on one round at a time. This is noted here so the diagnostic is not
over-interpreted; the fix belongs to the training step.

## 6. Acceptance checks

The step is complete when all of the following hold and are recorded in
`docs/reports/01_data_contract_and_preprocessing.md`:

1. `scripts/preprocess_fitness.py --all` runs end to end from the raw DiMSum files on CPU
   and regenerates every output in section 2 from scratch.
2. `filter_funnel.csv` reproduces the counts in `docs/project_overview.md` section 4 for all
   three rounds. Any discrepancy is explained, not silently accepted.
3. `numbering.py` unit tests pass: 32/32 mature, 0/32 construct.
4. `schema.validate` passes on every file written under `data/processed/`.
5. `scripts/statistics.py` runs for all three rounds and writes per-round outputs with no
   filename collisions.
6. Tag-mutant counts are 11 / 29 / 79 for r1 / r2 / r3, the length filter yields
   460 / 799 / 3255 and the noise filter 424 / 746 / 3094; no row has `wt == True` unless it
   is byte-identical to that round's reference construct.
7. Each round's reference appears in its own round with `fitness_average == 0` and
   `nham == 0`, and each round's winner appears in its own round's final dataset — MID1sc11 in
   r1 and MID1sc12 in r2 flagged `fitness_estimable == False` with `NaN` fitness, MID1sc13 in
   r3 estimable at `fitness_average == 8.666`.
8. Re-running any script with the same config and seed reproduces byte-identical tables.
9. No absolute path appears in any `.py`; no data file is staged for commit.

## 7. Notes

- Round 2's intermediate table is `Mid1_r2_merged.csv`; the r2 raw summary is the largest of
  the three at 859 MB. Stream it, do not load it whole.
- Variants that fail the length filter are frameshift and early-stop products and are
  numerous; they are expected and should be counted, not treated as errors.
- The canonical names are `count_sort{1,2,3}` and `fitness_sort{1,2,3}`. The inherited
  `*_repl*` names wrongly imply independent replication; these are three stringency sorts.
  The legacy adapter in `schema.py` maps the old names on read, and nothing writes them.
