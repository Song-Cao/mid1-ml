# Benchmark snapshot manifest

Snapshot: **2026-12-09 18:57:35 UTC**

Source branch: `step/03-benchmark`

Pre-fix benchmark commit: `cff7d05`

Current code commits: `97a5366`, `9272161`, `8bced37`

The source trees were stable across a two-second modification-time check and had no open file
handles. No files were skipped. The Modal workspace was disabled externally at 18:29 UTC, so
the three remote jobs were terminated rather than left executing. Completed raw fold artefacts
remain on the persistent volume and were also backed up locally under the ignored
`results/runs/modal_interrupted_backup_20261209/` directory.

Status meanings:

- **FINAL** — unaffected by the neural budget correction, or already rerun and verified.
- **PROVISIONAL** — expected to change only marginally after a completed refit.
- **SUPERSEDED** — contains invalid neural-arm numbers from the under-budget pre-fix fit.
- **PENDING** — planned output not yet produced.

Correction to the requested starting classification: arm 3 is **FINAL**, not provisional. The
expanded ridge grid through (10^5) has already been run; arm 3 again selected α=1000 in every
fold, which is now an interior rather than boundary solution. The regenerated CPU tables were
byte-identical.

| Path within snapshot | Modification time (UTC) | Producer | Status | Interpretation |
|---|---|---|---|---|
| `figures/additive_null_vs_arms_by_nham.png` | 2026-12-09T13:32:44Z | current rerun, local regeneration | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `figures/additivity_baseline_r1.png` | 2026-12-08T10:34:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/additivity_baseline_r2.png` | 2026-12-08T10:35:05Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/additivity_baseline_r3.png` | 2026-12-08T10:35:41Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/benchmark_metrics_by_arm.png` | 2026-12-09T04:38:23Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `figures/benchmark_spearman_by_arm.png` | 2026-12-09T04:38:22Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `figures/combinability_r1.png` | 2026-12-08T10:34:51Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/combinability_r2.png` | 2026-12-08T10:35:05Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/combinability_r3.png` | 2026-12-08T10:35:41Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/coverage_matrix_r1.png` | 2026-12-08T10:34:51Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/coverage_matrix_r2.png` | 2026-12-08T10:35:05Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/coverage_matrix_r3.png` | 2026-12-08T10:35:41Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/cross_round_shared_scatter.png` | 2026-12-07T21:48:53Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r1_G1D.png` | 2026-12-08T10:34:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r1_N82K.png` | 2026-12-08T10:34:53Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r1_Q32K.png` | 2026-12-08T10:34:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r1_Q43R.png` | 2026-12-08T10:34:53Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r1_Q44L.png` | 2026-12-08T10:34:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r1_Q6E.png` | 2026-12-08T10:34:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r1_S80T.png` | 2026-12-08T10:34:53Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r1_Y59N.png` | 2026-12-08T10:34:53Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r2_G1D.png` | 2026-12-08T10:35:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r2_N82K.png` | 2026-12-08T10:35:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r2_Q32K.png` | 2026-12-08T10:35:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r2_Q43R.png` | 2026-12-08T10:35:07Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r2_Q44L.png` | 2026-12-08T10:35:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r2_Q6E.png` | 2026-12-08T10:35:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r2_S80T.png` | 2026-12-08T10:35:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r2_Y59N.png` | 2026-12-08T10:35:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r3_G1D.png` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r3_N82K.png` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r3_Q32K.png` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r3_Q43R.png` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r3_Q44L.png` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r3_Q6E.png` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r3_S80T.png` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis/r3_Y59N.png` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/epistasis_scatter.png` | 2026-12-09T13:32:57Z | current rerun, local regeneration | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `figures/esmc_backbone_comparison.png` | 2026-12-09T04:40:13Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `figures/external_validation_first24.png` | 2026-12-09T04:43:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Uses the selected ridge models only; preliminary polyclonal validation remains final for this snapshot. |
| `figures/fitness_average_distribution_r1.png` | 2026-12-08T10:24:48Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/fitness_average_distribution_r2.png` | 2026-12-08T10:26:29Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/fitness_average_distribution_r3.png` | 2026-12-08T10:28:12Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/fitness_distribution_by_round.png` | 2026-12-07T21:48:53Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/fitness_std_distribution_r1.png` | 2026-12-08T10:24:48Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/fitness_std_distribution_r2.png` | 2026-12-08T10:26:29Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/fitness_std_distribution_r3.png` | 2026-12-08T10:28:12Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/mutability_r1.png` | 2026-12-08T10:34:51Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/mutability_r2.png` | 2026-12-08T10:35:05Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/mutability_r3.png` | 2026-12-08T10:35:40Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/nham_distribution_r1.png` | 2026-12-08T10:34:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/nham_distribution_r2.png` | 2026-12-08T10:35:05Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/nham_distribution_r3.png` | 2026-12-08T10:35:41Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/noise_filter_trend_composition.png` | 2026-12-08T10:33:47Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/position_set_overlap_r1.png` | 2026-12-08T10:34:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/position_set_overlap_r2.png` | 2026-12-08T10:35:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/position_set_overlap_r3.png` | 2026-12-08T10:35:41Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/cross_sort_correlations_r1.png` | 2026-12-08T10:24:48Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/cross_sort_correlations_r2.png` | 2026-12-08T10:26:30Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/cross_sort_correlations_r3.png` | 2026-12-08T10:28:12Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/curve_fit_performance_r1.png` | 2026-12-08T10:24:50Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/curve_fit_performance_r2.png` | 2026-12-08T10:26:34Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/curve_fit_performance_r3.png` | 2026-12-08T10:28:20Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/curve_fits_top_bottom_r1.png` | 2026-12-08T10:24:51Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/curve_fits_top_bottom_r2.png` | 2026-12-08T10:26:35Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/curve_fits_top_bottom_r3.png` | 2026-12-08T10:28:21Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/fitness_trend_r1.png` | 2026-12-08T10:24:49Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/fitness_trend_r2.png` | 2026-12-08T10:26:31Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/fitness_trend_r3.png` | 2026-12-08T10:28:14Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/proline_fitness_r1.png` | 2026-12-08T10:24:49Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/proline_fitness_r2.png` | 2026-12-08T10:26:31Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/proline_fitness_r3.png` | 2026-12-08T10:28:13Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/sequence_length_r1.png` | 2026-12-08T10:24:49Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/sequence_length_r2.png` | 2026-12-08T10:26:30Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/sequence_length_r3.png` | 2026-12-08T10:28:13Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/stop_codon_fitness_r1.png` | 2026-12-08T10:24:49Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/stop_codon_fitness_r2.png` | 2026-12-08T10:26:31Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/stop_codon_fitness_r3.png` | 2026-12-08T10:28:13Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/tag_mutant_fitness_r1.png` | 2026-12-08T10:24:49Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/tag_mutant_fitness_r2.png` | 2026-12-08T10:26:31Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/qc/tag_mutant_fitness_r3.png` | 2026-12-08T10:28:13Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/suggestion_stability.png` | 2026-12-09T04:46:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/trajectory.png` | 2026-12-08T10:35:43Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/winner_recovery_percentiles.png` | 2026-12-09T04:46:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/zero_shot_vs_fitness_r1.png` | 2026-12-08T22:56:57Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/zero_shot_vs_fitness_r2.png` | 2026-12-08T22:56:58Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `figures/zero_shot_vs_fitness_r3.png` | 2026-12-08T22:56:59Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/additivity_baseline.csv` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/benchmark_by_nham.csv` | 2026-12-09T13:32:44Z | current rerun, local regeneration | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/benchmark_cpu_hyperparameters.csv` | 2026-12-09T13:11:15Z | current rerun, local regeneration | **FINAL** | Expanded ridge grid rerun completed; arm 3 still selected α=1000, now an interior grid point. |
| `tables/benchmark_main.csv` | 2026-12-09T04:36:15Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/benchmark_main_cpu.csv` | 2026-12-09T13:11:15Z | current rerun, local regeneration | **FINAL** | CPU-only rerun completed under the expanded ridge grid; values are final. |
| `tables/benchmark_split_membership.csv` | 2026-12-08T22:32:23Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/combinability_variants_r1.csv` | 2026-12-08T10:34:49Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/combinability_variants_r2.csv` | 2026-12-08T10:34:57Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/combinability_variants_r3.csv` | 2026-12-08T10:35:14Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/contrastive_anchor_schemes.csv` | 2026-12-09T04:36:59Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/contrastive_pair_metrics.csv` | 2026-12-09T04:38:22Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/coverage_matrix_r1.csv` | 2026-12-08T10:34:50Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/coverage_matrix_r2.csv` | 2026-12-08T10:35:04Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/coverage_matrix_r3.csv` | 2026-12-08T10:35:39Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/coverage_summary.csv` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/cross_round_pairwise_diagnostics.csv` | 2026-12-07T21:48:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/cross_round_reference_ladder.csv` | 2026-12-07T21:48:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/cross_round_shared_variants.csv` | 2026-12-07T21:48:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/cross_sort_consistency.csv` | 2026-12-07T21:48:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/ct_fitness1_ablation.csv` | 2026-12-09T04:38:08Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/curve_fit_summary.csv` | 2026-12-08T10:28:21Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/dataset_ablation.csv` | 2026-12-09T04:39:17Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/dataset_ablation_recurrent_sequences.csv` | 2026-12-09T04:39:18Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Sequence-recurrence audit is independent of neural fitting. |
| `tables/epistasis_capture.csv` | 2026-12-09T13:32:56Z | current rerun, local regeneration | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/epistasis_motif_matrix_r1.csv` | 2026-12-08T10:34:50Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/epistasis_motif_matrix_r2.csv` | 2026-12-08T10:35:04Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/epistasis_motif_matrix_r3.csv` | 2026-12-08T10:35:39Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/epistasis_variants_r1.csv` | 2026-12-08T10:34:49Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/epistasis_variants_r2.csv` | 2026-12-08T10:34:57Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/epistasis_variants_r3.csv` | 2026-12-08T10:35:14Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/esmc_backbone_comparison.csv` | 2026-12-09T04:40:12Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/external_validation_candidates.csv` | 2026-12-09T02:29:35Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Uses the selected ridge models only; preliminary polyclonal validation remains final for this snapshot. |
| `tables/external_validation_metrics.csv` | 2026-12-09T04:43:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Uses the selected ridge models only; preliminary polyclonal validation remains final for this snapshot. |
| `tables/external_validation_predictions.csv` | 2026-12-09T04:43:52Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Uses the selected ridge models only; preliminary polyclonal validation remains final for this snapshot. |
| `tables/feature_summary.csv` | 2026-12-08T22:56:55Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/filter_funnel.csv` | 2026-12-08T10:28:21Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/model_ablation_linear_subsets.csv` | 2026-12-09T13:12:39Z | current rerun, local regeneration | **FINAL** | CPU-only rerun completed under the expanded ridge grid; values are final. |
| `tables/model_ablations.csv` | 2026-12-09T04:38:08Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/mutation_combinability_r1.csv` | 2026-12-08T10:34:51Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/mutation_combinability_r2.csv` | 2026-12-08T10:35:04Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/mutation_combinability_r3.csv` | 2026-12-08T10:35:40Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/mutation_count_extrapolation.csv` | 2026-12-09T13:15:17Z | current rerun, local regeneration | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/noise_filter_fitness_bias.csv` | 2026-12-08T10:28:21Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/noise_filter_trend_composition.csv` | 2026-12-08T10:33:46Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/pair_distance_ablation.csv` | 2026-12-09T04:37:42Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/position_set_overlap_r1.csv` | 2026-12-08T10:34:51Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/position_set_overlap_r2.csv` | 2026-12-08T10:35:04Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/position_set_overlap_r3.csv` | 2026-12-08T10:35:40Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/positional_scores_r1.csv` | 2026-12-08T10:34:49Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/positional_scores_r2.csv` | 2026-12-08T10:34:57Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/positional_scores_r3.csv` | 2026-12-08T10:35:14Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/reference_and_winner_tracking.csv` | 2026-12-08T10:28:21Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/round_extrapolation.csv` | 2026-12-09T13:15:17Z | current rerun, local regeneration | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/selected_models.csv` | 2026-12-09T04:36:59Z | pre-fix run (`cff7d05` or earlier) | **SUPERSEDED** | Contains neural-arm values fitted with one to two orders of magnitude too few optimiser steps. |
| `tables/suggestion_observed_overlap.csv` | 2026-12-09T04:46:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/suggestion_stability.csv` | 2026-12-09T04:46:06Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/tag_mutant_fitness_summary.csv` | 2026-12-08T10:28:21Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/top_variant_recurrent_positions_r1.csv` | 2026-12-08T10:34:51Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/top_variant_recurrent_positions_r2.csv` | 2026-12-08T10:35:04Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/top_variant_recurrent_positions_r3.csv` | 2026-12-08T10:35:40Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/top_variants_r1.csv` | 2026-12-08T10:34:51Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/top_variants_r2.csv` | 2026-12-08T10:35:04Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/top_variants_r3.csv` | 2026-12-08T10:35:40Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/trajectory.csv` | 2026-12-08T10:35:42Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/winner_recovery.csv` | 2026-12-09T13:32:57Z | current rerun, local regeneration | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/zero_shot_scores.csv` | 2026-12-08T22:56:55Z | pre-fix run (`cff7d05` or earlier) | **FINAL** | Unaffected by the neural step-budget correction; present as is. |
| `tables/benchmark_top_ranking.csv` | — | current rerun | **PENDING** | Combined top-of-ranking table awaits the corrected neural predictions. |
| `tables/neural_training_history.csv` | — | current rerun | **PENDING** | Per-epoch histories await completion of all corrected neural folds. |
| `tables/neural_selected_epochs.csv` | — | current rerun | **PENDING** | Selected epoch and floor/ceiling status await completion of all corrected neural folds. |
| `figures/neural_training/arm5_esm2_mean_mlp.png` | — | current rerun | **PENDING** | Convergence plot awaits corrected arm 5 completion. |
| `figures/neural_training/arm7_esm2_mean_contrastive.png` | — | current rerun | **PENDING** | Convergence plot awaits corrected arm 7 completion. |
| `figures/neural_training/arm8_esm2_residue_cnn.png` | — | current rerun | **PENDING** | Convergence plot awaits corrected arm 8 completion. |
| `figures/neural_training/arm9_esm2_delta_cnn.png` | — | current rerun | **PENDING** | Convergence plot awaits corrected arm 9 completion. |
| `figures/neural_training/arm10_esm2_residue_ct.png` | — | current rerun | **PENDING** | Convergence plot awaits corrected arm 10 completion. |
