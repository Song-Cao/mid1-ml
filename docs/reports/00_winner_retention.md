# Report 00 — Why the round 1 and round 2 winners are missing

Diagnostic run ahead of step 01, because the filtering strategy depends on its outcome.
Computed directly from `Mid1_{r1,r2}_merged.csv` and `Variant_data_3_rounds_Mid1_{r1,r2}.csv`.

## Finding

The winners are not removed by a count threshold. **Their fitness is undefined.**

| | `count_input` | sort 1 | sort 2 | sort 3 | fitness |
|---|---|---|---|---|---|
| MID1sc10 (r1 parent) | 7941298 | 214859 | 183983 | 198999 | defined, 0 by construction |
| **MID1sc11 (r1 winner)** | **0** | 2 | 487 | 16252 | **NaN** |
| MID1sc11 (r2 parent) | 132779 | 25938 | 10083 | 958 | defined, 0 by construction |
| **MID1sc12 (r2 winner)** | **1** | 44 | 110 | 51074 | **NaN** |

Fitness is an enrichment score, essentially `log(count_sortN / count_input)`. With
`count_input = 0` it is undefined; with `count_input = 1` it is not estimated either. Both
winners therefore carry `NaN` in all three sort columns and are dropped by the stage that
requires a defined fitness.

The filter cascade was reconstructed exactly. The last three stages of the published funnel
are **fitness definedness**, not read counts:

| Stage | r1 | r2 |
|---|---|---|
| merged table | 480821 | 655052 |
| `fitness_sort1` defined | 2117 | 6930 |
| `fitness_sort1` and `2` defined | 748 | 3382 |
| all three defined | **531** | **1170** |

These reproduce the reported funnel values exactly, which confirms the mechanism.

## Why this matters

The loss is **selection-biased**. A variant that was rare in the input library is the least
estimable, because the denominator of its enrichment ratio is near zero — and rarity in the
input is not independent of how the campaign proceeded.

A caution against over-reading the counts: both winners rise monotonically through the
stringency series, sc11 from 2 to 487 to 16252 and sc12 from 44 to 110 to 51074, which looks
like a clear activity signal. It is not evidence of one. Their status as round winners comes
from downstream characterisation, not from these read counts; see the proxy test below for why
the counts alone cannot support that inference.

The scale is small but concentrated at the top. Of the variants that have sort-3 reads but
undefined fitness, only 8 in r1 and 25 in r2 exceed the 95th percentile of retained variants'
sort-3 read counts. This is not mass data loss; it is a precision failure at the extreme top
of the fitness distribution, which is the worst place for it in a project whose purpose is
finding the best variants.

Round 3 is unaffected: MID1sc13 is present with `fitness_average = +8.666`, the round maximum.
So the top-truncation applies to rounds 1 and 2 only.

## Can any fitness value be recovered for them?

No. This was tested rather than assumed, and the answer changes the recommendation.

The natural candidate is a **sort-progression score**, `log(count_sort3 / count_sort1)`, which
measures enrichment through the stringency series and needs no input count, so it is defined
for both winners. Evaluated against `fitness_average` on the variants where both quantities
exist:

| Score | r1 (n=531) | r2 (n=1170) |
|---|---|---|
| `log(c3/c1)` | Spearman 0.035 | Spearman 0.094 |
| `log(c3/c2)` | Spearman −0.100 | Spearman 0.049 |
| `log(c2/c1)` | Spearman 0.162 | Spearman 0.129 |

None of these tracks fitness. The top of the `log(c3/c1)` scale in r1 includes variants at
7.48 with `fitness_average = −0.04` and at 6.66 with 0.79. Sort-to-sort read ratios are
dominated by bottleneck sampling in the sorts, not by catalytic activity, which is precisely
why fitness is defined against the input library in the first place.

A pseudocount on `count_input` fares no better and is worse in one respect: it yields a number
on a scale that *appears* comparable to the real `fitness_average` column while resting on a
denominator that was never measured. A column like that will eventually be plotted on the same
axis as real fitness by someone who did not read this report.

**Conclusion: do not estimate fitness for these variants by any route.**

## Recommendation

Separate two decisions that were conflated in the first draft of this report:

1. **does the row exist in the dataset?** — yes
2. **does it carry a fitness value used in analysis?** — no

Implement exactly that:

- Carry every variant with read evidence in any sort into `data/processed/`, with its raw
  counts and a boolean `fitness_estimable`. Nothing is silently dropped.
- Leave `fitness_sort{1,2,3}`, `fitness_average` and `fitness_std` as `NaN` where the
  estimator is undefined. Add **no** lower bound, no pseudocount, no proxy column.
- Training, evaluation, correlations, statistics and every figure with a fitness axis select
  on `fitness_estimable == True`. No model behaviour or reported metric changes relative to
  the inherited pipeline.

Retention still earns its place, with no fitness value attached:

- the requirement that each round's winner appears in its own round's dataset is met
  structurally rather than by tuning a threshold;
- trajectory figures can mark where the winner sits in sequence space even though its fitness
  axis position is undefined;
- the retrospective test "did the model rank the variant that actually won highly?" needs the
  winner's **sequence** and the model's **prediction**, not its measured fitness. That test is
  possible with a fitness-free record and impossible if the row does not exist. For rounds 1
  and 2 it is one of the few external checks available on the suggestion pipeline;
- the funnel can state that *n* variants including the round winner were dropped for
  inestimable fitness, instead of silently reporting 531.

What is lost by not estimating: nothing that was ever available. The input count for these
variants was not measured, so no amount of post-hoc arithmetic recovers it.

## Reportable result

That a droplet-sorting enrichment estimator is undefined for variants absent from the input
library, and that no sort-internal ratio substitutes for it, is a methodological finding worth
stating in its own right. It also bounds what the models could have learned: the round 1 and
round 2 training sets did not contain the variants that won those rounds, and no reweighting
or imputation would have put them there.

## Consequences for step 01

- The cascade in `filters.py` is defined on fitness definedness, not raw counts. Name the
  stages accordingly so the funnel is self-documenting.
- `schema.py` gains `fitness_estimable: bool`. It does **not** gain a lower-bound or proxy
  fitness column; see the proxy test above.
- The acceptance check "each round's winner is present in its own round's final dataset" is
  met by retain-and-flag, and should be asserted in code, together with an assertion that
  every non-estimable row has `NaN` in all fitness columns.
- `filter_funnel.csv` must distinguish *dropped for lack of evidence* from *dropped for
  inestimable fitness*. They are different failures and only the second is recoverable.
