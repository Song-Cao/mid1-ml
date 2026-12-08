# Report 01c — Variant statistics, provenance, and cross-round diagnostics

## Scope

Implemented the two preprocessing review fixes followed by sections 3, 4, and 5 of
`docs/plans/01_data_contract_and_preprocessing.md` in four ordered commits. The work covers
read-supported retention, canonical combinability and epistasis, trajectory and top-variant
analysis, mutational coverage, mutation-order distributions, the additive baseline, raw-file
provenance, and diagnostic evidence for cross-round incomparability. No alignment method was
implemented.

The legacy Q3 + IQR noise gate remains implemented as a counterfactual diagnostic but is
disabled by `noise_filter.apply: false`. The model population is therefore the full-length
estimable set: 460 / 799 / 3,255 variants in r1–r3. `fitness_std` remains an unweighted
reported column.

Every mature-numbered statistical output states and applies the same convention:
`fitness_estimable=True; tag_substitutions=0; mature positions 1..95`. Tag mutants remain in
the canonical model data but are excluded from positional, epistasis, coverage, trajectory,
and additivity analyses.

## Implementation decisions

1. The retained canonical predicate requires a full construct and at least one read across
   sorts 1–3. Fitness-inestimable records with such evidence remain flagged; variants with no
   selected-sort evidence are omitted. The funnel now ends with `retained_canonical`.
2. Validation is 15%, carved from the former 75% training allocation; the inherited 25% test
   holdout is preserved, giving 60/15/25.
3. Positional combinability is the fraction of additive-estimable higher-order participations
   that meet both inherited conditions. Counts of all participations, additive-estimable
   participations, and combinable participations are retained beside it.
4. The coverage CSV has 95 rows and 19 ordered non-parent alternatives per position. The
   `alternate_residues` column records the position-specific residue ordering, while cell
   values are observed variant counts and coverage uses nonzero cells.
5. Additivity is reported only where every constituent single mutant exists in that round.
   Missing constituents are named per variant, and strata with fewer than three complete
   variants emit an explicit status with null regression values.
6. The eight motif columns are the seven final MID1sc13 states plus transient Q43R. Presence
   is identified from the actual mature residue state, while additive constituents retain
   the round-parent mutation convention.
7. Raw provenance uses SHA-256 over first 1 MiB, last 1 MiB, and decimal byte length. This
   detects silent large-file replacement without full hashing 652–859 MB inputs.
8. Cross-round diagnostics use the pre-noise, full-length estimable population, which is the
   population behind the standing 48/37/1 intersection result. Deming regression uses an
   error-variance ratio of 1.0 and deterministic 2,000-draw paired bootstrap intervals.
9. For the noise-filter signal check, HML and LMH are the monotone classes; HLM, MHL, MLH,
   and LHM are non-monotone. The configured Q3 + IQR threshold defines removed versus
   retained counterfactual groups. This test is retained as descriptive evidence, but the
   later review established that non-monotonicity was not the relevant signal-loss mechanism.
10. Mutation-level combinability is the same fraction used for positional combinability,
    grouped by the individual mutation carried by each higher-order variant. Ranking is by
    score, then additive-estimable support, total higher-order support, position, and mutant
    residue; all support counts remain in the table so sparse perfect scores are visible.
11. The position-overlap analysis contains only three first-party sets: positions recurring
    in the top 20, top-decile mutability positions, and top-decile positional combinability
    positions. It does not use a slide-derived candidate set.
12. The noise gate is a reversible configuration choice. `filter_funnel.csv` still reports
    the 424 / 746 / 3,094 variants that would pass and marks the stage
    `applied_to_output=False`; the written model population retains all 460 / 799 / 3,255.
    No inverse-variance or other `fitness_std` weighting is introduced.

## Deviations and limitations

No threshold or scientific definition was tuned to reproduce a desired conclusion. Round 3
is the primary round for combinability and motif interpretation. Round 2 has only 47 singles
at 40 positions and 8.1% substitution coverage, so its mutability and additive-completeness
results are coverage-limited. Round 1 has 344 singles but only 104 higher-order variants, so
its combinability fractions are participation-limited. The per-round descriptive tables are
still emitted, but no strong ranking claim is made for r1 or r2. Unsupported values remain
null rather than being imputed.

The slide-33 combinability list is not reproduced; under overview section 4a this is recorded,
not reconciled. Our first-party r3 result is the ranked
[mutation-combinability table](../../results/tables/mutation_combinability_r3.csv), and its
position-level counterpart is the
[overlap table](../../results/tables/position_set_overlap_r3.csv).

The equal-variance Deming intervals are extremely wide for the small, weakly correlated
shared sets: their widths are 92.389 and 15.683. They are labelled
`uninformative_insufficient_power`, not as positive evidence for identity. This does not
establish transferability: r1–r2 Spearman is 0.046, r2–r3 is 0.368, r1–r3 has one point, and
the same reference sequences have strongly round-dependent fitness. No alignment was
attempted.

The six-class trend composition differs between counterfactual retained and removed variants
in every round, but that test addressed the wrong hypothesis. Signal is lost through
steepness: `corr(fitness_average, fitness_std)` is positive in r1–r3 (0.120, 0.282, 0.192).
In r2, the gate would remove 50% of the top 1%, and the removed set has mean fitness +2.375
versus −0.095 for the kept set. The noise gate is therefore disabled for every round.
The full means, medians, top-tail removal fractions, and correlations are in
[noise_filter_fitness_bias.csv](../../results/tables/noise_filter_fitness_bias.csv).

The inherited train/test counts (318/106, 558/188, 2,319/775) no longer apply. Those splits
were defined after the biased gate, so prior group-meeting model results are non-comparable
with models trained on the current canonical population rather than merely awaiting rerun.

## Acceptance results

| Check | Actual result |
|---|---|
| Review retention | r1 13,506 → 13,506; r2 51,094 → 51,094; r3 57,897 → 57,897 written rows |
| Analytical populations | Model data 460 / 799 / 3,255; counterfactual gate would retain 424 / 746 / 3,094 |
| Noise-filter fitness bias | Positive fitness/dispersion correlations in all rounds; r2 removes 50% of top 1%; gate disabled |
| Reference tolerance | Parent fitness uses `np.isclose(..., atol=1e-12)`, not float equality |
| Trajectory | Exact section-2a transitions and cumulative sets, including position-6 revisit and position-43 full reversion |
| Motif epistasis | Three 760-row (95 × 8) long-form matrices written |
| Top variants | Three ranked 20-row tables plus recurrent-position tables written |
| Mutation combinability | Ranked individual-mutation tables written with numerator, denominator, and higher-order support |
| Position-set overlap | Three-set membership tables and figures written for every round |
| Single-mutant support | r1 344 at 95 positions; r2 47 at 40; r3 177 at 86 |
| Complete additive multi-mutants | r1 100/104; r2 498/722; r3 2,065/2,998 |
| Unsupported strata | r1 `nham=5` and r3 `nham=7` explicitly marked `insufficient_complete_variants` |
| Model-dataset substitution coverage | r1 347/1,805 (19.22%); r2 146/1,805 (8.09%); r3 420/1,805 (23.27%) |
| Cross-round shared sets | r1–r2 48 (Spearman 0.046); r2–r3 37 (0.368); r1–r3 1 (not estimable) |
| Cross-sort consistency | All 18 Pearson/Spearman coefficients and deterministic bootstrap intervals written; Spearman range 0.506–0.841 |
| Provenance | Three raw fingerprints written with sizes 652,001,924 / 859,359,768 / 778,022,638 bytes and row counts 1,306,636 / 1,721,640 / 1,556,801 |
| Determinism | Rerunning `statistics.py --all` and `cross_round_diagnostics.py` left SHA-1 hashes of every results CSV byte-identical |
| Tests | 65 passed |
| Data staging | No raw or processed data file staged; committed outputs are manuscript tables and figures only |

## Main quantitative observations

Overall additive fits differ sharply by round. For all complete multi-mutants, r1 has slope
−0.029, R² 0.001, and Spearman −0.026; r2 has slope 0.499, R² 0.244, and Spearman 0.480;
r3 has slope 0.628, R² 0.386, and Spearman 0.654. Additivity is therefore a meaningful r3
baseline but is not supported as a general description of r1.

In the primary r3 analysis, MID1sc13 is the top observed variant (fitness 8.666), followed by
`Q32K,S48T,G49D,S80T` (8.098). The most recurrent top-20 positions are 32 (17/20), 43
(9/20), 80 (9/20), and 82 (6/20); the complete ranked variants and mutation sets are in
[top_variants_r3.csv](../../results/tables/top_variants_r3.csv). At mutation resolution,
`E6Q` ranks first (7/7 combinable), followed by `S94Y` (11/15) and `A67V` (2/3). These are
descriptive fractions with their support, not adjusted effect estimates.

The r3 top-20 recurrent set overlaps top-decile mutability at positions 32 and 43, and
top-decile positional combinability at 50 and 94. Mutability and combinability overlap at 19,
and 69; no position belongs to all three sets. This first-party overlap is what the set
figure reports.

The disabled gate would change substitution coverage only modestly, but it preferentially
removes enriched variants. In r2, 51/53 counterfactually removed variants are monotone LMH,
and their mean fitness exceeds the kept set by 2.47 units. `fitness_std` is preserved for
reporting, but using it as either a hard gate or an inverse-variance weight would reproduce
the same directional bias.

Within-round sort agreement is consistently positive and substantially stronger than
cross-round agreement. This supports the mean-over-sorts target within a round while leaving
the round-specific scales incomparable, exactly the distinction section 5 was designed to
test.
