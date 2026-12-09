"""One persistent Modal session for all MID1 language and structural features."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTAINER_ROOT = Path("/workspace/mid1")
ARTIFACT_ROOT = Path("/artifacts")
LOCAL_GIT_COMMIT = (
    subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    if modal.is_local()
    else None
)

app = modal.App("mid1-features")
artifacts_volume = modal.Volume.from_name(
    "mid1-feature-artifacts", create_if_missing=True
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git", "wget")
    .pip_install(
        "torch==2.11.0",
        "transformers==4.57.6",
        "accelerate==1.15.0",
        "esm==3.4.1.post1",
        "numpy==1.26.4",
        "pandas==2.2.3",
        "pyarrow==17.0.0",
        "matplotlib==3.9.4",
        "scipy==1.14.1",
        "PyYAML==6.0.2",
        "biopython==1.85",
        "ml-collections==0.1.1",
        "dm-tree==0.1.8",
    )
    .run_commands(
        "python -m pip install --no-build-isolation --no-deps ProDy==2.4.1",
        "git clone https://github.com/dauparas/LigandMPNN.git /opt/LigandMPNN",
        "git -C /opt/LigandMPNN checkout 26ec57ac976ade5379920dbd43c7f97a91cf82de",
        "mkdir -p /opt/LigandMPNN/model_params",
        "wget -q https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_010_25.pt -O /opt/LigandMPNN/model_params/ligandmpnn_v_32_010_25.pt",
        "wget -q https://files.ipd.uw.edu/pub/ligandmpnn/proteinmpnn_v_48_020.pt -O /opt/LigandMPNN/model_params/proteinmpnn_v_48_020.pt",
    )
    .add_local_dir(
        REPO_ROOT,
        str(CONTAINER_ROOT),
        copy=True,
        ignore=[".git/**", ".venv/**", "data/**", "results/**", "**/__pycache__/**"],
    )
)
for round_id in ("r1", "r2", "r3"):
    image = image.add_local_file(
        REPO_ROOT / "data" / "processed" / f"variant_data_{round_id}.csv",
        str(CONTAINER_ROOT / "data" / "processed" / f"variant_data_{round_id}.csv"),
        copy=True,
    )
image = image.add_local_file(
    REPO_ROOT / "data" / "structures" / "5OD1.cif",
    str(CONTAINER_ROOT / "data" / "structures" / "5OD1.cif"),
    copy=True,
)
external_candidates = (
    REPO_ROOT / "results" / "tables" / "external_validation_candidates.csv"
)
if external_candidates.exists():
    image = image.add_local_file(
        external_candidates,
        str(CONTAINER_ROOT / "results" / "tables" / external_candidates.name),
        copy=True,
    )


@app.function(
    image=image,
    gpu="A100-40GB",
    memory=32768,
    timeout=7200,
    volumes={str(ARTIFACT_ROOT): artifacts_volume},
)
def run_all_features(git_commit: str) -> dict[str, object]:
    """Validate inputs, generate every artefact, commit the Volume, and exit."""
    import sys

    os.environ["MID1_ENVIRONMENT"] = "modal"
    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER_ROOT / "src"))
    os.chdir(CONTAINER_ROOT)
    from crossfit.modal_provenance import verify_staged_inputs
    from crossfit.modal_runtime import (
        attach_artifact_volume,
        run_script,
        write_session_manifest,
    )

    input_gate = verify_staged_inputs(CONTAINER_ROOT)
    features = attach_artifact_volume(CONTAINER_ROOT, ARTIFACT_ROOT)
    run_script(CONTAINER_ROOT, "build_features.py")
    run_script(CONTAINER_ROOT, "prepare_structure.py")
    run_script(CONTAINER_ROOT, "generate_language_features.py", ["--backbone", "esm2"])
    run_script(CONTAINER_ROOT, "generate_language_features.py", ["--backbone", "esmc"])
    run_script(
        CONTAINER_ROOT,
        "generate_structure_features.py",
        [
            "--repository",
            "/opt/LigandMPNN",
            "--checkpoint-root",
            "/opt/LigandMPNN/model_params",
        ],
    )
    outputs = sorted(path for path in features.iterdir() if path.is_file())
    inputs = sorted((CONTAINER_ROOT / "data" / "processed").glob("variant_data_r?.csv"))
    inputs.append(CONTAINER_ROOT / "data" / "structures" / "5OD1.cif")
    write_session_manifest(
        features / "modal_session.json", inputs=inputs, outputs=outputs, device="cuda"
    )
    artifacts_volume.commit()
    return {
        "input_gate": input_gate,
        "feature_files": len(outputs),
        "feature_bytes": sum(path.stat().st_size for path in outputs),
        "git_commit": git_commit,
    }


@app.function(
    image=image,
    gpu="A100-40GB",
    memory=32768,
    timeout=7200,
    volumes={str(ARTIFACT_ROOT): artifacts_volume},
)
def refresh_zero_shot_scores(git_commit: str) -> dict[str, object]:
    """Regenerate construct-difference PLL and inverse-folding scores, then exit."""
    import sys

    os.environ["MID1_ENVIRONMENT"] = "modal"
    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER_ROOT / "src"))
    os.chdir(CONTAINER_ROOT)
    from crossfit.modal_provenance import verify_staged_inputs
    from crossfit.modal_runtime import (
        attach_artifact_volume,
        run_script,
        write_session_manifest,
    )

    input_gate = verify_staged_inputs(CONTAINER_ROOT)
    features = attach_artifact_volume(CONTAINER_ROOT, ARTIFACT_ROOT)
    run_script(CONTAINER_ROOT, "regenerate_zero_shot.py", ["--backbone", "all"])
    run_script(CONTAINER_ROOT, "prepare_structure.py")
    run_script(
        CONTAINER_ROOT,
        "generate_structure_features.py",
        [
            "--repository",
            "/opt/LigandMPNN",
            "--checkpoint-root",
            "/opt/LigandMPNN/model_params",
        ],
    )
    output_names = (
        "pll_esm2",
        "pll_esmc",
        "if_loglik_ligandmpnn",
        "if_loglik_ligandmpnn_no_ts",
        "if_loglik_proteinmpnn",
    )
    outputs = sorted(
        path
        for name in output_names
        for path in features.glob(f"{name}.*")
        if path.is_file()
    )
    inputs = sorted((CONTAINER_ROOT / "data" / "processed").glob("variant_data_r?.csv"))
    inputs.append(CONTAINER_ROOT / "data" / "structures" / "5OD1.cif")
    manifest_path = features / "modal_score_refresh.json"
    write_session_manifest(manifest_path, inputs=inputs, outputs=outputs, device="cuda")
    artifacts_volume.commit()
    return {
        "input_gate": input_gate,
        "score_files": len(outputs),
        "score_bytes": sum(path.stat().st_size for path in outputs),
        "git_commit": git_commit,
    }


@app.function(
    image=image,
    gpu="A100-40GB",
    memory=32768,
    timeout=3600,
    volumes={str(ARTIFACT_ROOT): artifacts_volume},
)
def generate_external_validation_features(git_commit: str) -> dict[str, object]:
    """Generate the 24 arbitrary-sequence ESM-2 mean features and terminate."""
    import sys

    os.environ["MID1_ENVIRONMENT"] = "modal"
    os.environ["MID1_GIT_COMMIT"] = git_commit
    sys.path.insert(0, str(CONTAINER_ROOT / "src"))
    os.chdir(CONTAINER_ROOT)
    from crossfit.modal_runtime import attach_artifact_volume, run_script

    features = attach_artifact_volume(CONTAINER_ROOT, ARTIFACT_ROOT)
    run_script(
        CONTAINER_ROOT,
        "generate_validation_features.py",
        [
            "--candidates",
            str(
                CONTAINER_ROOT
                / "results"
                / "tables"
                / "external_validation_candidates.csv"
            ),
        ],
    )
    outputs = sorted(features.glob("external_first24_mean_esm2.*"))
    artifacts_volume.commit()
    return {
        "feature_files": len(outputs),
        "feature_bytes": sum(path.stat().st_size for path in outputs),
        "git_commit": git_commit,
    }


@app.local_entrypoint()
def main(mode: str = "all") -> None:
    """Launch the one GPU session and print its persisted result."""
    if LOCAL_GIT_COMMIT is None:
        raise RuntimeError("the local entrypoint must run from a Git worktree")
    if mode == "all":
        result = run_all_features.remote(LOCAL_GIT_COMMIT)
    elif mode == "scores":
        result = refresh_zero_shot_scores.remote(LOCAL_GIT_COMMIT)
    elif mode == "external":
        result = generate_external_validation_features.remote(LOCAL_GIT_COMMIT)
    else:
        raise ValueError("mode must be 'all', 'scores' or 'external'")
    print(json.dumps(result, indent=2, sort_keys=True))
