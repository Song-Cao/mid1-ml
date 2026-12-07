# Review — step 01a, repository foundation

Reviewed at `afe3e25` on `step/01a-foundation`. Clean clone, dependencies installed,
`pytest tests/` → **24 passed**.

## Independently verified

Two claims could not be self-checked by the implementation, because the source files are
outside the repository. Both were confirmed against the authoritative sources:

- `REFERENCE_SEQUENCES` in `numbering.py` is byte-identical to `Mid1_reference_seqs.fasta`
  for all four references, 95 aa each.
- `VALIDATION_PANEL_MUTATIONS` in `tests/test_numbering.py` is exactly the set of 32 distinct
  point mutations in `mid1_song_mutants.xlsx`. Nothing missing, nothing invented.

The numbering contract, the trajectory reproduction and the position-6 and position-43
revisit assertions are correct.

## Must fix before section 2

### 1. The estimability invariant destroys the filter funnel

`schema.validate` enforces two rules:

- a row with `fitness_estimable == False` must carry `NaN` in **every** fitness column;
- a row with `fitness_estimable == True` must define **every** fitness column.

The plan's cascade counts variants with `fitness_sort1` defined (2117 in r1), then sort 1 and
2 (748), then all three (531). A variant with sorts 1 and 2 defined but sort 3 undefined is
non-estimable under this contract, so its sort-1 and sort-2 values must be wiped — which
destroys precisely the information the funnel is built from. Since
`data/processed/variant_data_unfiltered_{round}.csv` is a required deliverable, the contract
and the plan are currently in direct conflict.

**Resolution.** `fitness_estimable` means all three sorts are defined. Non-estimable rows must
carry `NaN` in `fitness_average` and `fitness_std` **only**; per-sort columns retain whatever
the estimator defined. This still guarantees that no unreliable aggregate fitness reaches any
analysis, which was the actual purpose of the invariant, while preserving the per-sort
pattern needed for the cascade and for the cross-sort consistency table.

### 2. Canonical sequences cannot contain an internal stop codon

`_is_canonical_sequence` requires every character but the last to be one of the 20 amino
acids, so a nonsense variant with an internal `*` fails validation. Such variants exist in the
data and are analysed: `hist_fitness_stop_codon_{round}.png` is a retained QC figure in the
plan, and the stop-codon fitness distribution is part of the dataset characterisation.

Decide explicitly whether the canonical table admits pre-length-filter rows. If it does, allow
internal `*` in `seq` and drop the `startswith("MAGS")` requirement to a warning for rows
flagged as length-filtered. If it does not, the plan must say that the QC figures are produced
from the merged table before canonicalisation, and `variant_data_unfiltered` must be defined
as post-length-filter only.

## Fix now, cheap here and painful later

### 3. `Mutation` sorts by residue letter, not position

`@dataclass(frozen=True, order=True)` orders by field declaration order, so `wild_type` is the
primary key. `sorted(mutations)` therefore yields `A39G, D95R, E46A, …` rather than positional
order. Nothing breaks today because `format_mutations` preserves input order, but the first
time any downstream code canonicalises a mutation set with `sorted()` it produces a
non-positional string.

Make `position` the primary sort key.

### 4. The `mutations` column has no canonical ordering

`"G50A,F91C"` and `"F91C,G50A"` both validate and denote the same variant. Every join,
groupby and deduplication across the pipeline is exposed to this. Require position-sorted
order in the contract and normalise on read in `adapt_legacy`. Pairs naturally with item 3.

## Notes, not blocking

- `REFERENCE_SEQUENCES` is a second source of truth alongside `Mid1_reference_seqs.fasta`.
  Correct today. Add a test that reads the FASTA when the configured raw root is present and
  asserts equality, so drift is caught rather than discovered.
- `configs/data.yaml` defines a two-way split (0.75 / 0.25), which reproduces the inherited
  counts. A validation split is a known required fix. Add `validation_fraction` to the config
  now, even if unused until the training step, so the three-way split is not re-litigated
  later.
- `seed_everything` calls `torch.use_deterministic_algorithms(True)` unconditionally. Some
  ops have no deterministic implementation and will raise at training time. Keep the flag,
  but expect to set `warn_only=True` when the models land.

## Verdict

Approve for merge after items 1 and 2, which are contract changes rather than code defects and
are cheapest now, before anything is written against the schema. Items 3 and 4 are small and
should ride along in the same change.
