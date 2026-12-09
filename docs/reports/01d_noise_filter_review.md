# Review — step 01d, noise-filter test and first-party motif tables

Reviewed at `3650710`. 63 tests pass; outputs byte-stable.

## The trend-class test was the wrong test

The implementation is correct and the result is correctly reported. I verified all three
rounds by hand: non-monotone classes are `{HLM, MHL, MLH, LHM}`, and removed variants are
*less* non-monotone than retained in r1 (0.25 against 0.557) and r2 (0.038 against 0.375),
while r3's slight enrichment (0.640 against 0.602) is not significant at p = 0.39. Given the
criterion I specified, `keep_filter` is the right call.

**The criterion was mine and it was wrong.** Non-monotonicity is not how this filter discards
signal. Steepness is.

A variant under strong selection is rare at sort 1 and abundant at sort 3. That is a large
spread across the three sorts, which is a large `fitness_std`, which is removal. The filter
therefore acts against exactly the variants the campaign is looking for — the same mechanism
that lost MID1sc11 and MID1sc12 in `docs/reports/00_winner_retention.md`, reappearing at a
different stage.

Measured on the full-length estimable variants:

| | kept, mean fitness | removed, mean fitness | top 1% removed | top 5% removed | top 10% removed |
|---|---|---|---|---|---|
| r1 | −1.570 | −1.302 | 20.0% | 17.4% | 10.9% |
| **r2** | **−0.095** | **+2.375** | **50.0%** | **37.5%** | **22.5%** |
| r3 | −0.456 | +0.362 | 3.0% | 9.8% | 7.4% |

`corr(fitness_average, fitness_std)` is positive in every round: +0.120, +0.282, +0.192. In r2
the removed set is better than the retained set by 2.5 fitness units on average, and half of
the round's top one per cent is deleted.

The r2 trend composition makes the mechanism visible: 51 of the 53 removed variants are LMH,
monotone increasing across stringency. The filter is not removing erratic measurements there.
It is removing the steepest improvers.

## Recommendation

Adopt the full-length estimable set — **460 / 799 / 3255** — as the canonical model dataset,
and stop using `fitness_std` as a gate. This follows the instruction already given: if the
filter discards signal, do not use it.

`fitness_std` is retained as a column and is not discarded as information. Do **not** convert
it into inverse-variance weights by default: because dispersion correlates positively with
fitness, inverse-variance weighting reintroduces the same bias in a softer form. Carry it as a
reported covariate, and settle its use with evidence rather than assumption by adding a
sensitivity analysis to the training step — filtered against unfiltered, unweighted against
inverse-variance weighted, scored on held-out rank correlation at the top of the fitness
distribution, which is where the project's claims live.

Consequences to record rather than discover later:

- every downstream count changes, and the inherited train/test splits (318/106, 558/188,
  2319/775) no longer apply;
- the group-meeting model results become non-comparable rather than merely needing
  regeneration;
- r2 changes most, which matters because r2 is already the weakest round for single-mutant
  coverage.

## A broader point worth carrying into the write-up

Two independent stages of this pipeline — the fitness estimator and the noise filter — both
fail in the same direction, against strongly enriched variants, for the same structural
reason. Enrichment produces both an undefined denominator and a large dispersion. That is a
single coherent methodological finding about droplet-sorting DMS rather than two unrelated
bugs, and it is worth stating as such.

## Other work in this step

The relabelled cross-round diagnostics and the first-party motif, recurrence, mutation-level
combinability and three-set overlap tables are correct and follow the provenance rule in
`docs/project_overview.md` section 4a. No further changes requested there.
