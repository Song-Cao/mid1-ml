# Review — step 02, features and embeddings

Reviewed at `cd9fc7a`. 80 tests pass; 4428 sequence-keyed and 4514 parent-keyed records with
zero missing joins; 5OD1 identities verified against MID1sc10 at all 94 modelled positions.
Approved, with one small fix and one finding that changes expectations for plan 03.

## Fix: tag-only mutants receive zero-shot scores of exactly zero

16 records carry `pll_esm2 = pll_esmc = if_loglik = 0.000` while differing from their parent.
All are tag mutants whose only difference lies inside `MAGS`. The cause is that the scores are
summed over the **mature mutation list**, which is empty for them by construction, so the sum is
over an empty set.

Mature-only numbering is a reporting convention, not a feature definition. Define `pll_*` and
`if_loglik` over **construct-coordinate differences from the parent**, which naturally includes
tag positions. Small change, 16 rows affected, but those rows currently claim to be identical to
the parent in every zero-shot feature.

Position 95 is unmodelled in 5OD1, so `if_loglik` cannot see substitutions there. Two validation
panel mutations, D95R and D95I, sit at that position. Record this as a known gap rather than
imputing.

## Finding: zero-shot scores carry almost no signal on r3

Spearman against `fitness_average`, parents excluded:

| | pll_esm2 | pll_esmc | if_loglik | if_loglik_no_ts | proteinmpnn |
|---|---|---|---|---|---|
| r1 (459) | +0.017 | +0.055 | +0.170 | +0.154 | +0.242 |
| r2 (798) | +0.355 | +0.358 | +0.321 | +0.319 | +0.235 |
| **r3 (3254)** | **+0.009** | **+0.046** | **+0.067** | **+0.093** | **+0.048** |

r3 is the primary benchmark round and every zero-shot score is effectively zero there. Three
consequences for plan 03, all of which should be stated as expectations before the runs rather
than explained afterwards:

- the augmented arms 2 and 3 will likely gain little or nothing over arm 1 on r3;
- the structural feature does not help on r3, which is a clean negative answer to the question
  "does structural information contribute" and is consistent with FLIP2, where structure-aware
  likelihood was the weakest baseline on IRED;
- one-hot ridge may well be competitive with or better than the ESM arms on r3, consistent with
  the MLDE literature finding that frozen PLM embeddings rarely beat one-hot on landscapes with
  a reasonable active fraction.

A plausible reading, to be offered as interpretation and not as established fact: r3 variants sit
in a tight, already-optimised neighbourhood of MID1sc12 at typically two to four substitutions,
and a pretrained likelihood cannot discriminate within such a cluster. r2 spans a broader and
less optimised region, which is where the zero-shot priors do work.

This raises the value of the round-wise extrapolation study, where the r1 and r2 priors are
informative, relative to the r3 cross-validation benchmark where they are not.
