# Step 02 — Features and embeddings

## 1. Implemented

- Sequence-keyed one-hot, frozen Georgiev AAindex, ESM-2 650M and ESM-C 600M mean and
  residue representations.
- Parent-keyed residue deltas, mutation-position pooling, masked pseudo-log-likelihood and
  three 5OD1 inverse-folding scores. Parent identifiers are keys and the corresponding parent
  sequences are stored and checked as provenance.
- Deterministic NumPy arrays, Parquet key tables, per-artefact JSON sidecars and an aggregate
  manifest. Loaders join keys and reject missing coverage or parent-sequence disagreement.
- A single-session Modal entrypoint adapted from the `crossfit.modal_runtime` and
  `crossfit.modal_provenance` pattern in Interpretable_PLM.

No legacy feature array was read or extended. All new arrays live in `data/features/`.

## 2. Dataset and keying

The model input comprises 4,514 estimable sequence-parent records and 4,428 unique canonical
sequences. Parent-independent features have 4,428 `seq` keys. Parent-relative features have
4,514 `(seq, parent)` keys and retain `parent_seq` in their key table. The contrastive dataset
remains a separate `(seq_A, seq_B)` concern and reads only parent-independent features.

The earlier count that 82 of 86 recurring sequences had different mutation strings was made
with pandas `nunique(dropna=True)`. Listing the four apparent exceptions exposes a NaN edge case:
after canonical empty-string normalization, all four actually have different parent-relative
mature mutation sets.

| Sequence | First record | Second record |
|---|---|---|
| `MAGSDSPLAEQIKNTLTFIGQANAAGRMDEVRTLQQNLHPLWAEYFRQTEGSGGSPLAQQIQNGHVLIHQARAAGRMDEVRRLSEKTLQLMKEYFQQSD*` | r1 / MID1sc10: `G1D,Q6E,Q43R,Y59N,N82K` | r3 / MID1sc12: empty |
| `MAGSGSPLAKQIKNTLTFIGQANAAGRMDEVRTLQQNLHPLWAEYFQQTEGSGGSPLAQQIQNGHVLIHQARAAGRMDEVRRLSEKTLQLMKEYFQQSD*` | r2 / MID1sc11: empty | r3 / MID1sc12: `D1G,E6K,R43Q` |
| `MAGSGSPLAQQIKNTLTFIGQANAAGRMDEVRTLQQNLHPLWAEYFQQTEGSGGSPLAQQIQYGHVLIHQARAAGRMDEVRRLSENTLQLMKEYFQQSD*` | r1 / MID1sc10: empty | r2 / MID1sc11: `K6Q,N59Y,K82N` |
| `MVGSGSPLAQQIKNTLTFIGQANAAGRMDEVRTLQQNLHPLWAEYFQQTEGSGGSPLAQQIQYGHVLIHQARAAGRMDEVRRLSENTLQLMKEYFQQSD*` | r1 / MID1sc10: empty, one tag substitution | r2 / MID1sc11: `K6Q,N59Y,K82N`, one tag substitution |

The first three are the round parents or expected cross-parent revertants. The fourth is the same
MID1sc10-background mature sequence with a tag substitution. Mutation calling is behaving as
specified; the edge case was the missing-value comparison used to summarize it.

## 3. 5OD1 selection and mapping

The source is RCSB 5OD1, SHA-256
`9800195155522dd82f87d69a8136ac38592798b7b8441dce46239037197c1c3a`.
PDB author chain A residues 1–94 map directly to mature residues 1–94. Every mapped identity
equals MID1sc10. Mature residue 95, the terminal Asp, is absent and is reported as an explicit
gap; it is not scored.

The exact selections are:

- primary LigandMPNN: chain-A protein, `ZN A 101`, and transition-state analogue `9RQ A 102`;
- LigandMPNN no-TS sensitivity: chain-A protein and `ZN A 101`;
- ProteinMPNN sensitivity: chain-A protein only.

The primary `if_loglik` and both sensitivities are the summed modeled-position log-likelihood of
the variant minus the corresponding named parent over construct-coordinate differences. Tag
positions and mature position 95 are absent from 5OD1 and therefore explicit unmodelled gaps;
PLL, which operates on the full construct, does score those substitutions. The implementation uses the official
LigandMPNN code at revision `26ec57ac976ade5379920dbd43c7f97a91cf82de`.

## 4. Decisions under AGENTS.md section 1

- Stable lexical key order makes repeated builds byte-reproducible; loaders nevertheless always
  join keys and never use another artefact's row order.
- Residue and residue-delta arrays are computed in float32 and stored in float16. Mean, mutpool
  and scalar scores remain float32.
- Mutation pooling uses a zero vector for a parent or tag-only variant because no mature-numbered
  position exists to pool. This preserves full key coverage without inventing a tag coordinate.
- Inverse-folding scores sum over modeled mature residues 1–94. No imputation is made for the
  unmodelled terminal residue 95.
- ThermoMPNN is optional in the plan and was not run; `ddg_thermompnn` is retained as an empty
  output column rather than substituted with another stability method.

## 5. Modal execution and outputs

The completed detached Modal run is
[`ap-7fBEvVNxG8JrkD5Ae5elhT`](https://modal.com/apps/sc2424/main/ap-7fBEvVNxG8JrkD5Ae5elhT).
It used an NVIDIA A100-SXM4-40GB with Python 3.12.10, PyTorch 2.11.0,
Transformers 4.57.6 and ESM 3.4.1.post1. The session wrote 46 files totalling
4,549,523,962 bytes to the persistent `mid1-feature-artifacts` volume and then exited. Input,
output and runtime hashes are in `data/features/modal_session.json`; the large feature directory
itself remains gitignored.

There are 15 keyed artefacts: two CPU features, five features for each language-model backbone,
and three inverse-folding scores. All indexes have zero missing keys. ESM-2 residue arrays have
shape 4,428 x 101 x 1,280 and ESM-C residue arrays have shape 4,428 x 101 x 1,152. Their
parent-relative delta counterparts have 4,514 rows. All four residue-level arrays are float16;
all other arrays are float32. Full dimensions and distribution summaries are in
`results/tables/feature_summary.csv`.

The within-round Spearman associations with `fitness_average` were:

| Round | PLL ESM-2 | PLL ESM-C | LigandMPNN | LigandMPNN no TS | ProteinMPNN |
|---|---:|---:|---:|---:|---:|
| r1 | 0.018 | 0.056 | 0.171 | 0.155 | 0.242 |
| r2 | 0.355 | 0.358 | 0.320 | 0.319 | 0.235 |
| r3 | 0.009 | 0.046 | 0.067 | 0.093 | 0.048 |

Thus the zero-shot scores carry appreciable rank signal in r2, much weaker signal in r1, and
little marginal rank signal in r3. This is descriptive evidence, not a model-selection decision.
The primary and no-TS LigandMPNN rankings are strongly similar (Spearman 0.955 over all records),
while primary LigandMPNN and ProteinMPNN are less similar (0.720). The underlying joined scores
are in `results/tables/zero_shot_scores.csv`, and the three round figures retain every point.

One non-scientific failed launch exposed that an in-process `sys.path` change is not inherited by
subprocesses; the shared Modal runner now sets `PYTHONPATH` explicitly. A later attached launch
was cancelled by a transient local DNS/heartbeat failure during structural scoring. The final
run was detached, repeated the complete pipeline from its CPU gate, committed its manifest, and
exited normally. Neither failed launch produced a completed session manifest.

## 6. Acceptance checks

1. **Pass:** all 15 arrays and indexes were validated against 4,428 sequence keys or 4,514
   `(seq, parent)` keys as appropriate. Every parent-relative artefact also passed the shared
   sequence-set assertion. Loaders were exercised with shuffled requests and returned request
   order rather than stored row order.
2. **Pass:** the batched-versus-one-at-a-time PLL test covers 20 variants and agrees to `1e-5`.
3. **Pass:** PDB chain-A author residues 1--94 match MID1sc10 at every mapped identity; mature
   position 95 is the explicit gap.
4. **Pass:** mutation pooling converts mature positions through `numbering.py` and asserts the
   construct index is mature position + 4.
5. **Pass:** no scaler is fitted per round or globally. One-hot is fixed and the committed
   Georgiev table is an already-standardized, versioned transform; its exact table and config
   checksums are persisted in the sidecars. There is therefore no fitted scaler object to save.
6. **Pass:** the arbitrary-sequence test gives byte-identical one-hot and AAindex output for a
   free-standing sequence and the same sequence taken from a dataset row.
7. **Pass:** a case-insensitive repository search outside the binding historical plan/report
   text finds no Rosetta code, configuration or project-overview reference.
8. **Pass:** artefact writers sort keys lexically and the byte-reproducibility test rewrites the
   array, Parquet index, sidecar and aggregate manifest with the same seed/config and compares
   every byte. The completed Modal session additionally records SHA-256 for all 46 outputs.

The local suite completed with **80 passed**. Parent rows have exactly zero for all five
parent-relative zero-shot columns, and all score arrays are finite.
