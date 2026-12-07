# Report 01a — Repository foundation

## Scope

Implemented section 1 only of `docs/plans/01_data_contract_and_preprocessing.md`:

- Python packaging and test configuration in `pyproject.toml`;
- environment-specific roots in `configs/paths.yaml` and deterministic data settings in
  `configs/data.yaml`;
- the canonical variant-table contract and legacy adapters in `src/mid1/schema.py`;
- mature/construct coordinate conversion, reference sequences and mutation operations in
  `src/mid1/numbering.py`;
- configuration, path, seeding, run-directory and manifest helpers in `src/mid1/utils.py`;
- focused unit tests for all three modules.

Sections 2–5 were not implemented. No preprocessing, statistics, provenance generation or
cross-round analysis was added, and no data file was created, changed, moved or copied.

## Implementation decisions

These choices were not fixed by the binding plan and do not change a scientific definition:

1. The four verified 95-aa references are immutable constants in `numbering.py`. Numbering
   assertions therefore do not depend on the presence or location of a raw FASTA file.
2. Mutation parsing uses a frozen `Mutation` value object. Mutation sets reject duplicate
   positions, and application checks each wild-type residue before changing a sequence.
3. The schema is exact and ordered. Validation rejects missing, extra or reordered columns;
   wrong dtypes; malformed 100-character construct sequences; invalid rounds; negative
   counts; inconsistent `wt`, `nham` and mutation strings; infinite fitness; and disagreement
   between `fitness_estimable` and fitness nullability.
4. `adapt_legacy` maps DiMSum-native names, space-separated names and the inherited
   `*_repl*` names. It rejects conflicting duplicate aliases, derives `fitness_estimable`
   only from complete fitness definedness, coerces dtypes losslessly and returns only the
   canonical columns so legacy names cannot propagate.
5. Runtime selection defaults to `local`, detects Colab and Modal from their environment
   variables, and permits an explicit `MID1_ENVIRONMENT` override. Relative processed,
   feature and result roots resolve against the project root in every environment. The local
   raw root points to the existing OneDrive `Mid1` folder; Colab and Modal use their expected
   mounted roots.
6. The explicit default seed is 42. The existing 75/25 train/test ratio is recorded in
   `configs/data.yaml`; no split is performed in this scope. Seeding covers Python, NumPy and
   PyTorch when PyTorch is installed, with deterministic PyTorch algorithms enabled by
   default.
7. Run directories use UTC `YYYYMMDDTHHMMSSZ_<label>` names. Manifests use sorted JSON and
   record the resolved config, seed, commit, device, wall-clock seconds, runtime environment,
   Python version and platform.

## Deviations

There was no scientific or implementation deviation from section 1.

## Acceptance checks

Only checks applicable to the requested section-1 subset were run.

| Check | Actual result |
|---|---|
| Unit tests | `24 passed in 8.73s` |
| Validation-panel numbering | 32/32 wild-type letters match MID1sc13 in mature numbering; 0/32 match when the same positions are incorrectly interpreted as construct numbering |
| Evolutionary trajectory | Exact transition and cumulative mutation strings from project overview section 2a reproduced |
| Position 6 revisit | `Q6K` followed by `K6E` asserted |
| Position 43 revisit | `Q43R` followed by `R43Q`; ancestral `Q` restored in MID1sc13 |
| Schema validation | Canonical estimable and fitness-free rows pass; drift, dtype/semantic violations and conflicting legacy aliases raise |
| Legacy adapters | DiMSum-native, space-separated and inherited replicate-name fixtures normalize to the canonical contract |
| Environment paths | Local, Colab, Modal and explicit override behavior tested; project-local output roots resolve correctly |
| Determinism helpers | Repeated Python and NumPy draws match under the same seed |
| Run persistence helpers | Timestamped run directory and deterministic JSON manifest tested |
| Python syntax | `python -m compileall -q src tests` passed |
| Absolute paths in Python | None found |
| Data files | None touched or staged |
| Git branch | `step/01a-foundation` |

The full-step acceptance checks for preprocessing, processed tables, statistics and generated
outputs are not applicable because sections 2–5 were explicitly out of scope.

## Data observations

The two validation batches contain exactly 32 distinct point mutations. All 32 agree with the
MID1sc13 residue under 95-aa mature numbering, while none agree when their numeric position is
applied directly to the 99-aa construct. This independently reproduces the stated numbering
diagnostic without reading data during the test run.

No additional data behavior was inspected in this foundation-only scope.
