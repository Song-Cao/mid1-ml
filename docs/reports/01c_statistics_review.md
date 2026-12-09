# Review — step 01c, statistics, provenance and cross-round diagnostics

Reviewed at `4235424` on `step/01a-foundation`. 58 tests pass; outputs byte-identical on rerun.

## Independently verified

- Trajectory reproduces `project_overview.md` section 2a exactly, including both revisits.
- Shared-variant counts and correlations match an independent computation to three decimals:
  48 / 37 / 1 with Spearman 0.046 and 0.368.
- Corrected retained counts (13470 / 51041) match the values predicted in the 01b review.
- Analytical funnel unchanged at 424 / 746 / 3094.
- Tag mutants excluded and `fitness_estimable` enforced throughout; every table carries its
  `analysis_convention`, which is exactly right.

## Must fix

### The Deming conclusion is vacuous and reads as the opposite of the truth

`cross_round_pairwise_diagnostics.csv` reports, for r1/r2, a slope of 0.054 with a confidence
interval of **[0.016, 92.4]**, and labels it `not_distinguishable_from_identity`. The interval
spans four orders of magnitude; it contains the identity because it contains almost every
positive number. The r2/r3 interval, [0.092, 15.8], is no better.

A reader skimming the column sees "not distinguishable from identity" and concludes the rounds
are comparable, which is the precise opposite of what the data supports. Replace the label
with `uninformative_insufficient_power`, drop `identity_slope_in_ci` or rename it so it cannot
be read as a positive finding, and add a `ci_width` column. The correct statement is that the
shared-variant sample has no power to estimate a scale relationship at all — not that the
relationship is consistent with identity.

## Corrections to earlier guidance

Three claims of mine are contradicted by these results. They are errors in the plan and in my
review comments, not in the implementation.

**The sparsity warning named the wrong round.** I flagged r1 as the round where
single-mutant-dependent analyses would fail. The coverage table shows the binding constraint is
elsewhere:

| | variants | single mutants | multi-mutants | substitution coverage |
|---|---|---|---|---|
| r1 | 414 | 316 | 97 | 19.2% |
| r2 | 717 | **47** | 669 | **8.1%** |
| r3 | 3026 | 166 | 2859 | 23.2% |

r2 is the single-mutant-sparse round, with 47 singles and 8.1% of the substitution space
observed. r1 fails for the opposite reason — plenty of singles, almost no higher-order variants
to test additivity against, which is why its additivity R² is 0.007 on 97 variants. **r3 is the
only round where combinability, epistasis and additivity are well powered.** Report r3 as
primary, r2 and r1 as limited, with the reason stated for each.

**Cross-sort consistency is weaker than the overview claims.** The overview says the three
sorts "agree well", justifying their mean as a target. The measured pattern is:

| | sorts 1–2 | sorts 2–3 | sorts 1–3 |
|---|---|---|---|
| r1 | 0.786 | 0.826 | 0.663 |
| r2 | 0.841 | 0.773 | 0.670 |
| r3 | 0.633 | 0.703 | **0.506** |

Adjacent sorts agree well; the extremes agree moderately; and r3 — the largest round and the
one the models are trained on — is weakest throughout. This is the signature of a **stringency
gradient, not replicate measurements**. The overview wording should be corrected to say so.

**The PelB-remnant hypothesis is dead**, as established in the 01b review and confirmed here.

## New finding worth acting on

Because the sorts form a gradient rather than replicates, `fitness_std` measures two different
things at once: measurement noise, and genuine stringency-dependent behaviour. A variant that
performs well at low stringency and poorly at high stringency has a large dispersion for
**biological** reasons.

The noise filter removes exactly those variants. The inherited pipeline already classifies
each variant's trend across sorts into six monotone and non-monotone classes, so this is
directly testable: report the trend-class composition of the variants removed by the noise
filter against those retained. If the removed set is enriched for non-monotone classes, the
filter is discarding signal rather than noise, and that materially affects what the models
can learn. This is a small addition and it belongs in step 1.

## Scientific results to carry forward

**Additivity decays sharply with mutation order.** In r3:

| nham | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Spearman | 0.831 | 0.738 | 0.582 | 0.378 | 0.101 |
| R² | 0.672 | 0.553 | 0.308 | 0.074 | 0.002 |

Doubles are well predicted by summing single-mutant fitness; by five or six substitutions the
additive model carries essentially no information. This is the null model the benchmark must
beat, and it localises precisely where a sequence-to-fitness method has to earn its keep.

**The group-meeting motif lists do not reproduce.** Of the eight combinable positions reported
on slide 33 — 6, 19, 45, 50, 80, 82, 89, 91 — only **19 and 50** appear in r3's top ten by
combinability. The plan asked for reproduction or contradiction without tuning, and this is a
contradiction in the same analysis, most likely because the original ran on the pre-repair
schema. Investigate before either list is used in the thesis. Note separately that the
winner-motif list is the trajectory the campaign actually took, which need not coincide with
top-decile mutability, so low overlap there is expected and is not evidence of error.

## Verdict

Approve after the Deming relabelling. The trend-class check should be added in the same change.
Step 01 is otherwise complete.
