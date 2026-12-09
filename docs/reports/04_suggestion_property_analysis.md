# Suggestion property analysis

## PRESENTABLE

### Headline

The 48 suggestions are not explained exactly by the recalled selection rule: it recovers
45/48 (93.8%) but nominates 88 variants in total (precision 51.1%). The three unexplained
singles are `D95R`, `F14Y`, and `Q58L`. Among singles, the only property that differs from a
mutability-matched control after correction is ESM-2 pseudo-log-likelihood: the selected set
is more sequence-plausible (Cliff's delta 0.608, 95% bootstrap CI 0.316 to 0.830,
BH-adjusted p = 0.0042; n = 24 versus 24). There is no evidence that the selected singles are
less stable: ThermoMPNN gives delta -0.104 (95% CI -0.422 to 0.217, adjusted p = 0.799;
n = 23 versus 23).

The clearest multi-mutant result is different. Against the non-selected variants in the
104-member shared candidate space, the selected multi-mutants have substantially lower
5OD1 LigandMPNN compatibility (delta -0.677, 95% CI -0.863 to -0.478, adjusted
p = 1.5e-5; n = 23 versus 69 after excluding position-95 variants). This is an
inverse-folding score, not a direct stability measurement, and the
comparison uses all selected multi-mutants even though only one is present in both ranked
input lists.

The preliminary first-plate polyclonal lysate rates do not support a property-level claim.
No association survives correction across the predeclared panel. The largest descriptive
signals are multi-mutant mean RSA (Spearman 0.650, 95% CI 0.090 to 0.978, adjusted p = 0.164;
n = 12) and multi-mutant inverse-folding score (0.629, 95% CI 0.089 to 0.893, adjusted
p = 0.164; n = 12). These data are range-restricted, polyclonal, and preliminary.

### Figures for slides

- Candidate-space property distributions with the selected singles overlaid:
  `results/figures/suggestions/A_single_property_distributions.png`.
- Effect sizes against mutability-matched controls:
  `results/figures/suggestions/B_matched_control_forest.png`.
- Selection-group comparisons, kept separate by variant class:
  `results/figures/suggestions/C1_single_selection_groups.png` and
  `results/figures/suggestions/C2_multi_selection_groups.png`.
- Preliminary polyclonal rate panels, with MID1sc13 marked as the reference and D1S absent:
  `results/figures/suggestions/D1_single_preliminary_activity.png` and
  `results/figures/suggestions/D2_multi_preliminary_activity.png`.
- Model-rank associations across the full shared spaces:
  `results/figures/suggestions/E1_single_model_rank_properties.png` and
  `results/figures/suggestions/E2_multi_model_rank_properties.png`.

### What the data cannot yet support

- They cannot identify a stability or solubility trade-off in the 48 selections. The
  mutability-matched ThermoMPNN contrast is null, FoldX was unavailable, and no suitable
  local point-mutation solubility predictor ran.
- They cannot validate activity-property relationships: the available assay has 11 singles
  and 12 multi-mutants, all model-selected, and uses preliminary polyclonal lysate.
- They cannot assign a 5OD1-derived value to mature position 95. Every structure-derived
  property for a variant containing D95 is `NaN`, not zero.
- They cannot compare the ridge and contrastive raw scores. Ridge reports absolute predicted
  fitness, whereas the contrastive output reports parent-relative improvement and is
  negative for every single substitution.
- They cannot infer why the selection rule has 43 false-positive nominations. The rule is a
  reconstruction from the ranked files, not the original selection script.

## 1. Inputs and candidate-space defects

All eight external inputs were resolved by their full configured paths. The ridge singles
file was required to contain `predicted_fitness`; the contrastive singles file was required
to contain `predicted_improvement`. This prevents identically named files in the contrastive
directory from being mistaken for ridge results.

The ridge singles table has 1,882 rows: one explicit parent, 76 tag-position substitutions,
and 1,805 mature substitutions. The contrastive table has one explicit parent plus the same
1,805 mature substitutions. All ranks used for comparison were recomputed in the mature
95 x 19 intersection. The explicit parent rows were retained in
`results/tables/suggestions/explicit_parent_rows.csv`: ridge assigns MID1sc13 an absolute
fitness of 2.503, while contrastive assigns it an improvement of -7.702. Those quantities
are not compared.

The multi-mutant files contain 4,018 ridge rows and 4,126 contrastive rows but only 104 exact
sequence/mutation-set matches. Ranks for those 104 were recomputed within that shared space.
The selected groups are:

| Class | Consensus | Ridge only | Contrastive only |
|---|---:|---:|---:|
| Single | 8 | 8 | 8 |
| Multi-mutant | 1 | 11 | 12 |

The actually tested first plate contains 23 suggested variants plus MID1sc13. D1S was
absent, as stated in the workbook, and the reference was added explicitly. The measured
column used is `normalized rate concentration normalized`; every use is labelled
"preliminary polyclonal lysate rate".

## 2. Reconstructed selection rule

Position mutability was defined before testing as the number of estimable, non-tag r3 single
substitutions observed at a mature position divided by 19. For a multi-mutant, the recalled
"position is mutable" clause was operationalised as at least one constituent position having
positive mutability. Consensus rank is the mean of the two within-intersection ranks. An
individual-model nomination uses that model's source-list rank because an individual-only
sequence has no shared-space rank.

The rule is:

1. mean consensus rank at most 20; or
2. either source-list rank at most 20 and operational mutability above zero.

It is not exact:

| Class | Actual | Rule nominations | Recovered | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Single | 24 | 33 | 21 | 0.875 | 0.636 |
| Multi-mutant | 24 | 55 | 24 | 1.000 | 0.436 |
| Overall | 48 | 88 | 45 | 0.938 | 0.511 |

The complete 43-extra list and all row-level decisions are in
`results/tables/suggestions/selection_rule_summary.csv` and
`results/tables/suggestions/selection_rule_reconstruction.csv`.

## 3. Predeclared property panel

The panel was fixed in `configs/suggestion_properties.yaml` before inferential testing:

- parent-relative ESM-2 pseudo-log-likelihood;
- parent-relative LigandMPNN log-likelihood on 5OD1;
- ThermoMPNN predicted delta-delta-G for modeled single substitutions;
- mean relative solvent accessibility, minimum distance to catalytic zinc, minimum distance
  to the bound transition-state analogue, and helix fraction at mutated positions;
- deltas in Kyte-Doolittle hydrophobicity, nominal net charge, Zamyatnin side-chain volume,
  and Chou-Fasman helix propensity;
- r3 position mutability and mean single-substitution fitness.

Shrake-Rupley SASA was divided by Tien maximum ASA. Secondary structure uses 5OD1's author
HELIX records; other modeled residues are labelled loop. The complete position table is
`results/tables/suggestions/position_properties.csv`.

ESM-2 PLL and LigandMPNN were evaluated relative to MID1sc13. ThermoMPNN's official model is
single-mutant only and 5OD1 carries the MID1sc10 sequence. Its reported value is therefore
the fixed-backbone parent adjustment
`ddG(5OD1 residue -> variant residue) - ddG(5OD1 residue -> MID1sc13 residue)`.
It is reported for singles only; multi-mutants are `NaN`, not an invented additive score.

Mature position 95 is absent from 5OD1. For `D95R` and the selected
`G50A,F91C,D95I`, RSA, structural distances, secondary structure, LigandMPNN, and ThermoMPNN
are all `NaN`. Assertions prevent a missing structural value from becoming zero.

## 4. Statistical results

Benjamini-Hochberg correction was applied within variant class and contrast across the full
property panel. Cliff's delta confidence intervals resample variants 1,000 times. Singles
and multi-mutants were never pooled.

### 4.1 Suggested variants against controls

For singles, the full-space comparison partly rediscovers the selection filter: selected
positions have greater r3 mutability and better mean r3 substitution fitness. The
mutability-matched comparison is the interpretable control. Only ESM-2 PLL remains
significant there (delta 0.608, 95% CI 0.316 to 0.830, adjusted p = 0.0042). LigandMPNN is
positive but uncertain (0.342, 95% CI 0.047 to 0.664, adjusted p = 0.156; n = 23 versus
23 after excluding D95R and its matched control). ThermoMPNN does
not differ (-0.104, 95% CI -0.422 to 0.217, adjusted p = 0.799).

No multi-mutant mutability-matched control was fabricated. Against the shared candidate
space, selected multi-mutants have lower LigandMPNN score (delta -0.677), smaller aggregate
side-chain-volume change (-0.594), lower RSA (-0.504), and larger helix-propensity change
(0.503); all four survive correction. Detailed n, medians, intervals, and p-values are in
`results/tables/suggestions/property_contrasts.csv`.

The three-way single selection-group tests find no corrected difference. The multi-mutant
consensus group has n = 1, so no Kruskal-Wallis p-value is reported. See
`results/tables/suggestions/selection_group_tests.csv`.

### 4.2 What each model ranks

Across 1,805 shared singles, lower (better) rank is associated most clearly with better r3
mean substitution fitness: ridge rho = -0.178 (95% CI -0.225 to -0.131; n = 1,634) and
contrastive rho = -0.331 (-0.375 to -0.289; n = 1,634). Both also weakly prefer higher ESM-2
PLL: ridge -0.107 (-0.151 to -0.062; n = 1,805), contrastive -0.158
(-0.203 to -0.110; n = 1,805).

ThermoMPNN goes opposite to the proposed destabilisation hypothesis. Better rank is weakly
associated with lower predicted delta-delta-G: ridge rank versus delta-delta-G rho = 0.069
(0.023 to 0.119; n = 1,786), contrastive 0.116 (0.073 to 0.168; n = 1,786). This is a weak
ranking tendency, not a selected-versus-control difference.

Across the 104 shared multi-mutants, 70 have complete 5OD1 coverage. Better rank among those
70 is associated with lower LigandMPNN compatibility: ridge rho = 0.517 (0.306 to 0.665),
contrastive 0.380 (0.180 to 0.568).
The complete table is `results/tables/suggestions/model_rank_property_correlations.csv`.

### 4.3 Preliminary polyclonal rate

The first plate has 11 singles and 12 multi-mutants. No property association survives panel
correction. The nominal multi-mutant signals for mean RSA and LigandMPNN are explicitly
treated as descriptive because the bootstrap intervals are wide and every tested variant
was model-selected. Results are in
`results/tables/suggestions/preliminary_activity_correlations.csv`; replicate-level means and
standard deviations are in `results/tables/suggestions/preliminary_polyclonal_activity.csv`.

## 5. Optional Tier-2 oracles

ThermoMPNN completed locally on CPU within the 45-minute box using the official repository at
revision `370f76ec62bd929f7425e311d8df04a0d094990f` and its bundled default checkpoint.
FoldX was not present, so no licensed binary was sought. SoluProt did not install from PyPI;
the official standalone package additionally requires TMHMM and USEARCH, and its own server
states that it is not intended to predict point-mutation effects. The stability/solubility
story therefore rests on ThermoMPNN plus the Tier-1 proxies, with no direct solubility oracle.
The audit table is `results/tables/suggestions/tier2_oracle_status.csv`.

## 6. Implementation decisions

- The analysis runs in a separate worktree and branch so no checkout, stash, configuration
  change, refit, or staging operation can affect the step-03 benchmark worktree.
- Candidate inputs are resolved only from the full paths in `configs/paths.yaml`; filenames
  are never globbed.
- Scores with different units are compared only by rank. Parent rows are retained and
  reported rather than silently removed.
- Multi-mutant model ranks are recomputed only in their 104-member exact intersection.
- The matched control samples one non-selected candidate per selected single with exactly
  matching operational mutability where available, using seed 42.
- A property is not tested if either group has fewer than five finite values. The
  multi-mutant consensus group is therefore descriptive only.
- Confidence intervals resample variants, not mutation pairs or assay replicates.
- Obsolete pooled single/multi figures produced during validation were moved to a recoverable
  temporary directory and are not part of the deliverable.

## 7. Acceptance and provenance

- 1,805/1,805 mature single substitutions resolve in both rank files after dropping exactly
  76 ridge tag candidates.
- Both blank-mutation parent rows are retained explicitly.
- All 48 workbook suggestions reproduce their stated MID1sc13-relative sequences.
- The 5OD1 gap is exactly mature position 95, and every structure-derived value for a D95
  variant is `NaN`.
- The property panel, correction families, seed, and 1,000-iteration bootstrap are recorded
  in `configs/suggestion_properties.yaml`.
- Machine-readable candidate, property, control, test, and activity tables live under
  `results/tables/suggestions/`; figures live under `results/figures/suggestions/`.
