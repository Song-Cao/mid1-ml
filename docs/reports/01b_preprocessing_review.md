# Review — step 01b, fitness preprocessing

Reviewed at `cdc32d7` on `step/01a-foundation`. Clean clone, 49 tests pass.

## Independently verified

- The filter funnel reproduces exactly on all three rounds. Stages for r1 and r2 were
  recomputed from `Mid1_{r1,r2}_merged.csv` and agree; r3 matches the reported values.
- `tag_mutant_fitness_summary.csv` agrees with an independent computation to the digit.
- `reference_and_winner_tracking.csv` traces MID1sc11 correctly: present at `read_prefilter`
  as non-estimable, lost at `fitness_sort1_estimable`.
- Separating the analytical cascade from the retained canonical records is the right
  structure and resolves the plan/contract tension cleanly.

**A correction to the plan, not to the implementation.** The plan asserted that all 11 r1 tag
mutants carry negative fitness. That was wrong — it came from a six-row sample. The true r1
range is −5.540 to +1.448 with 10 of 11 negative, as reported. Going further: across rounds
tag mutants are *not* systematically deleterious. Median fitness for tag versus non-tag is
−0.113 versus −0.066 in r2, and −0.123 versus −0.535 in r3, where tag mutants sit **above**
the rest of the library. The "PelB remnant may not be inert" hypothesis is not supported and
should not survive into the dataset characterisation. Flagging the discrepancy rather than
quietly matching the plan was the correct call.

## Must fix

### 1. The retained dataset ignores the read-evidence condition

`apply_filter_cascade` builds `unfiltered` as every full-length row in the merged frame, and
`filtered` as `~fitness_estimable | fitness_std < cutoff`. Because every non-estimable row
satisfies the first clause, the canonical output carries the entire merged table at full
length:

| | full-length rows | of which estimable | non-estimable with **no reads in any sort** |
|---|---|---|---|
| r1 | 406468 | 460 | **392962** |
| r2 | 539922 | 799 | **488828** |

So `variant_data_r1.csv` would hold roughly 406000 rows of which 424 are analytically usable —
0.1 percent. The retain-and-flag decision was about variants with **read evidence**, which is
what the plan specifies: "carry every variant with read evidence in any sort". Variants never
observed after selection are not evidence of anything and do not belong in a processed table.

Fix: add `count_sort1 + count_sort2 + count_sort3 > 0` to the retention predicate for both
`unfiltered` and `filtered`. Expected retained counts become roughly 13500 for r1 and 51100
for r2, dominated by non-estimable rows that were genuinely observed in at least one sort.
MID1sc11 and MID1sc12 are retained either way.

### 2. The funnel does not report what the output file contains

`filter_funnel.csv` records only the analytical cascade, terminating at 424 / 746 / 3094. A
reader would reasonably conclude the processed table has 424 rows for r1. Add a
`retained_canonical` row per round giving the size of the written table, so the funnel
describes both the analytical path and the artefact on disk.

## Notes, not blocking

- `minimum_input_count = 5` is an **inferred** parameter. It was reverse-engineered so the
  funnel reproduces, not read from the inherited `fitness_cal.py`. One parameter reproducing
  five stages across three rounds exactly is strong evidence it is right, but the report
  should label it inferred so a later reader does not mistake it for a value carried over from
  the original code.
- `fitness_std` uses population standard deviation (`pstdev`) over the three sorts. This is
  consistent with reproducing the noise filter exactly, so it is almost certainly the
  inherited convention; state it explicitly in the report, since sample versus population
  changes the cutoff.
- The reference's `fitness_average` is `-1.48e-16` rather than exactly zero. The acceptance
  check must use a tolerance; confirm it does rather than relying on float equality.
- `configs/data.yaml` still has no `validation_fraction`. Raised as a note in the 01a review
  and not yet actioned. Add it before the training step so the three-way split is settled.

## Verdict

Approve after items 1 and 2. Both are in `filters.py` and are small.
