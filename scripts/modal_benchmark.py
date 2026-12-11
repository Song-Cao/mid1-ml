"""Run all five ESM-2 benchmark arms in one persistent Modal GPU session."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

REPOSITORY = Path(__file__).resolve().parents[1]
CONTAINER = Path("/workspace/mid1")
FEATURES = Path("/features")
OUTPUTS = Path("/artifacts")
GIT_COMMIT = (
    subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True
    ).strip()
    if modal.is_local()
    else None
)

app = modal.App("mid1-benchmark")
feature_volume = modal.Volume.from_name("mid1-feature-artifacts")
benchmark_volume = modal.Volume.from_name(
    "mid1-benchmark-artifacts", create_if_missing=True
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.11.0",
        "numpy==1.26.4",
        "pandas==2.2.3",
        "pyarrow==17.0.0",
        "scipy==1.14.1",
        "scikit-learn==1.6.1",
        "PyYAML==6.0.2",
    )
    .add_local_dir(
        REPOSITORY,
        str(CONTAINER),
        copy=True,
        ignore=[
            ".git/**",
            ".venv/**",
            ".pytest_cache/**",
            "data/**",
            "results/**",
            "**/__pycache__/**",
        ],
    )
)
for round_id in ("r1", "r2", "r3"):
    image = image.add_local_file(
        REPOSITORY / "data" / "processed" / f"variant_data_{round_id}.csv",
        str(CONTAINER / "data" / "processed" / f"variant_data_{round_id}.csv"),
        copy=True,
    )
image = image.add_local_file(
    REPOSITORY / "results" / "tables" / "benchmark_split_membership.csv",
    str(CONTAINER / "results" / "tables" / "benchmark_split_membership.csv"),
    copy=True,
)
image = image.add_local_file(
    REPOSITORY / "results" / "tables" / "epistasis_variants_r3.csv",
    str(CONTAINER / "results" / "tables" / "epistasis_variants_r3.csv"),
    copy=True,
)


def _run_arm10_fold1_l40s(git_commit: str) -> dict[str, object]:
    """Run the real arm-10 fold-1 work unit on the production cache."""
    import os
    import sys
    import time

    os.environ["MID1_FEATURE_ROOT"] = str(FEATURES / "features")
    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER / "src"))
    os.chdir(CONTAINER)
    started = time.perf_counter()
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mid1_training_entry", CONTAINER / "scripts" / "training.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load training entry point")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    output = module.train_gpu_arms(
        str(CONTAINER / "configs" / "benchmark.yaml"),
        str(OUTPUTS / "benchmark_gpu_arms"),
        persist=benchmark_volume.commit,
        arms_to_run=("arm10_esm2_residue_ct",),
        force=False,
        cache_root=OUTPUTS / "cache",
        folds_to_run=(0,),
        selection_root=OUTPUTS / "benchmark_gpu_arms",
    )
    benchmark_volume.commit()
    history = module.pd.read_csv(
        output / "arm10_esm2_residue_ct_fold0_history.csv"
    )
    total_fold_seconds = float(history["fold_wall_clock_seconds"].max())
    return {
        "git_commit": git_commit,
        "requested_gpu_class": "L40S",
        "actual_gpu_class": module.torch.cuda.get_device_name(),
        "mean_epoch_seconds": float(history["epoch_seconds"].mean()),
        "median_epoch_seconds": float(history["epoch_seconds"].median()),
        "total_fold_seconds": total_fold_seconds,
        "peak_rss_gib": float(history["peak_rss_gib"].max()),
        "average_cpu_cores": float(history["average_cpu_cores"].max()),
        "selected_epoch": int(history["selected_epoch"].iloc[0]),
        "stopping_bound": str(history["stopping_bound"].iloc[0]),
        "container_wall_clock_seconds": time.perf_counter() - started,
    }


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=16384,
    timeout=86400,
    retries=10,
    volumes={str(FEATURES): feature_volume, str(OUTPUTS): benchmark_volume},
)
def run_arm10_fold1_l40s(git_commit: str) -> dict[str, object]:
    """Run and measure arm-10 fold 1 on a right-sized L40S container."""
    return _run_arm10_fold1_l40s(git_commit)


@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=10240,
    timeout=86400,
    retries=10,
    volumes={str(FEATURES): feature_volume, str(OUTPUTS): benchmark_volume},
)
def run_gpu_arms(
    git_commit: str,
    arms_to_run: tuple[str, ...],
    force: bool = False,
    folds_to_run: tuple[int, ...] | None = None,
) -> dict[str, object]:
    """Train a staged subset of neural arms, commit each fold, and terminate."""
    import os
    import sys
    import time

    os.environ["MID1_FEATURE_ROOT"] = str(FEATURES / "features")
    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER / "src"))
    os.chdir(CONTAINER)
    started = time.perf_counter()
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mid1_training_entry", CONTAINER / "scripts" / "training.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load training entry point")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    output = module.train_gpu_arms(
        str(CONTAINER / "configs" / "benchmark.yaml"),
        str(OUTPUTS / "benchmark_gpu_arms"),
        persist=benchmark_volume.commit,
        arms_to_run=arms_to_run,
        force=force,
        cache_root=OUTPUTS / "cache",
        folds_to_run=folds_to_run,
    )
    benchmark_volume.commit()
    files = [path for path in output.rglob("*") if path.is_file()]
    return {
        "git_commit": git_commit,
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "wall_clock_seconds": time.perf_counter() - started,
    }


@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=10240,
    timeout=86400,
    retries=10,
    volumes={str(FEATURES): feature_volume, str(OUTPUTS): benchmark_volume},
)
def run_pair_sweep(git_commit: str) -> dict[str, object]:
    """Run the four arm-7 pair-distance settings in one follow-up GPU session."""
    import os
    import sys
    import time

    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER / "src"))
    os.chdir(CONTAINER)
    started = time.perf_counter()
    from mid1.pair_sweep import train_ct_without_fitness, train_pair_distance_sweep

    output = train_pair_distance_sweep(
        CONTAINER / "configs" / "benchmark.yaml",
        FEATURES / "features",
        OUTPUTS / "benchmark_gpu_arms" / "selected_hyperparameters.json",
        OUTPUTS / "pair_distance_sweep_fold1",
        persist=benchmark_volume.commit,
        cache_root=OUTPUTS / "cache",
    )
    ct_output = train_ct_without_fitness(
        CONTAINER / "configs" / "benchmark.yaml",
        FEATURES / "features",
        OUTPUTS / "benchmark_gpu_arms" / "selected_hyperparameters.json",
        OUTPUTS / "ct_without_fitness_fold1",
        persist=benchmark_volume.commit,
        cache_root=OUTPUTS / "cache",
    )
    benchmark_volume.commit()
    files = [
        path
        for root in (output, ct_output)
        for path in root.rglob("*")
        if path.is_file()
    ]
    return {
        "git_commit": git_commit,
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "wall_clock_seconds": time.perf_counter() - started,
    }


@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=10240,
    timeout=86400,
    retries=10,
    volumes={str(FEATURES): feature_volume, str(OUTPUTS): benchmark_volume},
)
def run_pooled_ablation(
    git_commit: str,
    arms_to_run: tuple[str, ...] | None = None,
    folds_to_run: tuple[int, ...] | None = None,
) -> dict[str, object]:
    """Train arms 7 and 10 on pooled rounds against the unchanged r3 folds."""
    import os
    import sys
    import time

    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER / "src"))
    os.chdir(CONTAINER)
    started = time.perf_counter()
    from mid1.pooled_training import train_pooled_contrastive_arms

    output = train_pooled_contrastive_arms(
        CONTAINER / "configs" / "benchmark.yaml",
        FEATURES / "features",
        OUTPUTS / "benchmark_gpu_arms" / "selected_hyperparameters.json",
        OUTPUTS / "pooled_round_ablation",
        persist=benchmark_volume.commit,
        cache_root=OUTPUTS / "cache",
        arms_to_run=arms_to_run,
        folds_to_run=folds_to_run,
    )
    benchmark_volume.commit()
    files = [path for path in output.rglob("*") if path.is_file()]
    return {
        "git_commit": git_commit,
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "wall_clock_seconds": time.perf_counter() - started,
    }


@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=10240,
    timeout=86400,
    retries=10,
    volumes={str(FEATURES): feature_volume, str(OUTPUTS): benchmark_volume},
)
def run_esmc_cnn(git_commit: str) -> dict[str, object]:
    """Train the conditionally selected arm-8 CNN with ESM-C residue states."""
    import os
    import sys
    import time

    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER / "src"))
    os.chdir(CONTAINER)
    started = time.perf_counter()
    from mid1.esmc_benchmark import train_esmc_residue_cnn

    output = train_esmc_residue_cnn(
        CONTAINER / "configs" / "benchmark.yaml",
        FEATURES / "features",
        OUTPUTS / "benchmark_gpu_arms" / "selected_hyperparameters.json",
        OUTPUTS / "esmc_residue_cnn",
    )
    benchmark_volume.commit()
    files = [path for path in output.rglob("*") if path.is_file()]
    return {
        "git_commit": git_commit,
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "wall_clock_seconds": time.perf_counter() - started,
    }


@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=10240,
    timeout=86400,
    retries=10,
    volumes={str(FEATURES): feature_volume, str(OUTPUTS): benchmark_volume},
)
def run_esmc_mean_mlp(git_commit: str) -> dict[str, object]:
    """Train the ESM-C pooled-mean MLP on the corrected five-fold schedule."""
    import os
    import sys
    import time

    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER / "src"))
    os.chdir(CONTAINER)
    started = time.perf_counter()
    from mid1.esmc_benchmark import train_esmc_mean_mlp

    output = train_esmc_mean_mlp(
        CONTAINER / "configs" / "benchmark.yaml",
        FEATURES / "features",
        OUTPUTS / "benchmark_gpu_arms" / "selected_hyperparameters.json",
        OUTPUTS / "esmc_mean_mlp",
        persist=benchmark_volume.commit,
        cache_root=OUTPUTS / "cache",
    )
    benchmark_volume.commit()
    files = [path for path in output.rglob("*") if path.is_file()]
    return {
        "git_commit": git_commit,
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "wall_clock_seconds": time.perf_counter() - started,
    }


@app.local_entrypoint()
def main(mode: str = "stage2", force: bool = False) -> None:
    """Launch the requested persistent benchmark worker."""
    if GIT_COMMIT is None:
        raise RuntimeError("run from a git worktree")
    if mode == "gpu":
        result = run_gpu_arms.remote(
            GIT_COMMIT,
            (
                "arm5_esm2_mean_mlp",
                "arm7_esm2_mean_contrastive",
                "arm8_esm2_residue_cnn",
                "arm9_esm2_delta_cnn",
                "arm10_esm2_residue_ct",
            ),
            force,
        )
    elif mode == "stage2":
        result = run_gpu_arms.remote(
            GIT_COMMIT,
            ("arm7_esm2_mean_contrastive", "arm10_esm2_residue_ct"),
            force,
        )
    elif mode == "stage2_fold5":
        result = run_gpu_arms.remote(
            GIT_COMMIT,
            ("arm10_esm2_residue_ct",),
            force,
            (4,),
        )
    elif mode == "stage3":
        result = run_gpu_arms.remote(
            GIT_COMMIT,
            (
                "arm5_esm2_mean_mlp",
                "arm8_esm2_residue_cnn",
                "arm9_esm2_delta_cnn",
            ),
            force,
        )
    elif mode == "arm5_folds123":
        result = run_gpu_arms.remote(
            GIT_COMMIT,
            ("arm5_esm2_mean_mlp",),
            force,
            (0, 1, 2),
        )
    elif mode == "arm5_folds45":
        result = run_gpu_arms.remote(
            GIT_COMMIT,
            ("arm5_esm2_mean_mlp",),
            force,
            (3, 4),
        )
    elif mode == "arm8":
        result = run_gpu_arms.remote(
            GIT_COMMIT,
            ("arm8_esm2_residue_cnn",),
            force,
        )
    elif mode == "arm9":
        result = run_gpu_arms.remote(
            GIT_COMMIT,
            ("arm9_esm2_delta_cnn",),
            force,
        )
    elif mode == "pair_sweep":
        result = run_pair_sweep.remote(GIT_COMMIT)
    elif mode == "pooled":
        result = run_pooled_ablation.remote(GIT_COMMIT)
    elif mode == "pooled_arm7":
        result = run_pooled_ablation.remote(
            GIT_COMMIT, ("arm7_pooled_rounds",), None
        )
    elif mode == "pooled_arm10_folds123":
        result = run_pooled_ablation.remote(
            GIT_COMMIT, ("arm10_pooled_rounds",), (0, 1, 2)
        )
    elif mode == "pooled_arm10_folds45":
        result = run_pooled_ablation.remote(
            GIT_COMMIT, ("arm10_pooled_rounds",), (3, 4)
        )
    elif mode == "esmc":
        result = run_esmc_cnn.remote(GIT_COMMIT)
    elif mode == "esmc_mean_mlp":
        result = run_esmc_mean_mlp.remote(GIT_COMMIT)
    elif mode == "l40s_production_fold":
        result = run_arm10_fold1_l40s.remote(GIT_COMMIT)
    else:
        raise ValueError(
            "mode must be gpu, stage2, stage2_fold5, stage3, arm5_folds123, "
            "arm5_folds45, arm8, arm9, pair_sweep, pooled, pooled_arm7, "
            "pooled_arm10_folds123, pooled_arm10_folds45, esmc, esmc_mean_mlp, or "
            "l40s_production_fold"
        )
    print(json.dumps(result, indent=2, sort_keys=True))
