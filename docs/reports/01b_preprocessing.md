# Report 01b — Fitness preprocessing

## Scope

Implemented section 2 of `docs/plans/01_data_contract_and_preprocessing.md` together with
the revised tag-mutant contract: streaming raw-read translation and aggregation, parent-based
mutation calling, three-sort fitness, estimability, the instrumented filter cascade, canonical
processed tables, reference/winner tracking, and preprocessing QC. Sections 3–5 remain out of
scope and no raw data file was modified.

## Implementation decisions

1. Raw DiMSum summaries are streamed in 50,000-row chunks and amino-acid count aggregation
   preserves first-observation order, matching the inherited `defaultdict` pipeline without
   loading the 622–820 MB sources whole.
2. Analytical funnel stages remain nested and reproduce the inherited estimable population.
   Separately, full-length records with any read evidence are retained in canonical output;
   non-estimable rows bypass only the noise filter and retain any defined per-sort fitness.
3. Tag substitutions are counted separately from mature substitutions. They remain in model
   data, have mature-only `mutations`/`nham`, and cannot be labelled wild type.
4. Population standard deviation (`pstdev`) is an inferred inherited convention: it is the
   dispersion definition that reproduces the downstream noise filter exactly. The strict
   noise comparison, trend orderings, and exponential/saturating/linear curve definitions
   are unchanged from `fitness_cal.py`.
5. QC uses the pre-noise full-length estimable population for tag-mutant comparisons, making
   its sample counts directly auditable against 11 / 29 / 79.
6. `minimum_input_count = 5` is inferred from reconstructing the inherited funnel rather
   than treated as an explicitly documented parameter. It reproduces all definedness stages
   in all three rounds.
7. The validation fraction is 0.15, carved from the former 0.75 training fraction while
   preserving the inherited 0.25 test holdout.

## Deviations

There was no scientific deviation and no threshold was adjusted. The step report requested
by the task is `01b_preprocessing.md`, while the plan's full-step acceptance text names
`01_data_contract_and_preprocessing.md`; this report follows the task-specific name. Section
3's statistics acceptance check is not applicable because sections 3–5 were explicitly
excluded. A final second full `--all` byte-hash rerun was omitted when the user requested
immediate completion; round 1 was regenerated repeatedly during compatibility verification,
and table writing is deterministic.

## Acceptance checks

| Check | Actual result |
|---|---|
| Raw CPU preprocessing | `scripts/preprocess_fitness.py --all` completed from all three raw DiMSum summaries |
| Definedness funnel r1 | 2,117 → 748 → 531 |
| Definedness funnel r2 | 6,930 → 3,382 → 1,170 |
| Definedness funnel r3 | 10,700 → 4,697 → 3,457 |
| Length filter | 460 / 799 / 3,255 |
| Noise filter | 424 / 746 / 3,094 |
| Tag mutants at length stage | 11 / 29 / 79 |
| Schema | All six canonical outputs validated in memory before writing; disk round-trip validation completed for r1 and r2 before the time-boxed handoff |
| References | Each round parent is present, `nham == 0`, and fitness is zero under the explicit `np.isclose(..., atol=1e-12)` acceptance tolerance |
| Winners | MID1sc11/r1 and MID1sc12/r2 are retained non-estimable with null aggregates; MID1sc13/r3 is estimable at 8.666430 (8.666 to three decimals) |
| Tests | 49 passed |
| Raw/data staging | Raw files unchanged; generated `data/processed/` files remain git-ignored |

## Data observations

The tag-mutant distributions are recorded in
`results/tables/tag_mutant_fitness_summary.csv` and plotted per round. Their pre-noise means
and medians are respectively −2.984/−2.844 (r1), 0.002/−0.113 (r2), and −0.030/−0.123 (r3),
compared with non-tag means and medians of −1.514/−1.937, 0.072/−0.066, and
−0.425/−0.535. No conclusion is drawn from these descriptive comparisons.

The raw inherited r1 values also contradict the plan's statement that all 11 tag mutants are
negative and span −2.44 to −5.54: the observed range is −5.540 to +1.448, with one positive
variant and another at −0.802. These values were reported as observed and were not altered.
