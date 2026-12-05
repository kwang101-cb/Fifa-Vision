"""The shared local/Databricks data contract and experiment bookkeeping."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Iterator

import numpy as np
import pandas as pd
import torch
import yaml


PROJECT = Path(__file__).resolve().parents[1]
CATALOG_SCHEMA = "kwang_serverless_stable_catalog/kwang_fifa_vision"
WORKSPACE = "/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer"


@dataclass
class ProjectData:
    environment: str
    real: pd.DataFrame
    anime: pd.DataFrame
    artifacts: Path
    prepared: Path


def load_config(name: str) -> dict:
    config = yaml.safe_load((PROJECT / "configs" / f"{name}.yaml").read_text())
    if name != "global":
        shared = load_config("global")
        config["temporal_fps"] = shared["temporal_fps"]
        config["requested_base_environment"] = shared["databricks_environment"]
        if "temporal" in config:
            config["temporal"]["temporal_fps"] = shared["temporal_fps"]
        if "animatediff" in config:
            config["animatediff"]["temporal_fps"] = shared["temporal_fps"]
    return config


def load_data(environment: str = "auto", local_raw_root: str | Path | None = None,
              artifact_root: str | Path | None = None) -> ProjectData:
    """Return the same manifests and path types locally and on Databricks.

    Model datasets use image paths produced from these videos. All structured shot
    columns remain manifest/evaluation metadata. Shootout attempts are excluded.
    """
    if environment == "auto":
        environment = "databricks" if os.environ.get("DATABRICKS_RUNTIME_VERSION") else "local"
    if environment not in {"local", "databricks"}:
        raise ValueError("environment must be auto, local, or databricks")
    if environment == "databricks":
        volume = Path("/Volumes") / CATALOG_SCHEMA
        real_root = volume / "soccer_goal_metadata"
        anime_root = volume / "anime_raw_media"
        default_artifacts = volume / "style_transfer_artifacts"
    else:
        configured_root = local_raw_root or os.environ.get("S2A_LOCAL_RAW_ROOT")
        raw = Path(configured_root).expanduser() if configured_root else PROJECT.parents[1] / "Raw_Data"
        real_root, anime_root = raw / "preliminary_training", raw / "anime"
        default_artifacts = PROJECT / "artifacts"
    artifacts = Path(artifact_root or default_artifacts).expanduser().resolve()
    real = pd.read_csv(real_root / "labels.csv")
    shootout = real["is_shootout"].astype(str).str.lower().isin({"true", "1"})
    real = real.loc[~shootout].copy()
    for value in real["clip_file"]:
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "clips":
            raise ValueError(f"Unexpected preliminary-training clip path {value!r}")
    real["clip_path"] = real["clip_file"].map(lambda value: str(real_root / value))
    real = real.sort_values("clip_id").reset_index(drop=True)
    rows = []
    for path in sorted(anime_root.glob("*.mp4")):
        parts = path.stem.split("__", 2)
        if len(parts) != 3 or len(parts[2]) != 11:
            continue
        series, kind, source_id = parts
        rows.append({"clip_id": path.stem, "clip_path": str(path), "series": series,
                     "kind": kind, "source_group": f"{series}/{source_id}"})
    anime = pd.DataFrame(rows, columns=["clip_id", "clip_path", "series", "kind", "source_group"])
    return ProjectData(environment, real, anime, artifacts, artifacts / "prepared" / "v1")


def set_device(environment: str = "auto") -> torch.device:
    if environment == "auto":
        environment = "databricks" if os.environ.get("DATABRICKS_RUNTIME_VERSION") else "local"
    if environment == "databricks" or torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def config_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def manifest(prepared: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(prepared / f"{name}.csv")


@contextmanager
def tracked_run(data: ProjectData, track: str, config: dict, name: str) -> Iterator[tuple]:
    import mlflow
    if data.environment == "databricks":
        mlflow.set_tracking_uri("databricks")
        experiment = f"{WORKSPACE}/experiments/{track}"
    else:
        data.artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{data.artifacts / 'mlflow.db'}")
        experiment = f"soccer2anime-{track}"
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment,
                artifact_location=(data.artifacts / "mlflow_artifacts" / track).as_uri())
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name) as run:
        output = data.artifacts / "runs" / track / run.info.run_id
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        mlflow.log_artifact(str(output / "config.yaml"))
        mlflow.set_tags({"project": "soccer2anime", "track": track,
                         "environment": data.environment, "config_hash": config_hash(config)})
        ready = data.prepared / "READY.json"
        if ready.is_file():
            dataset = json.loads(ready.read_text())
            mlflow.set_tags({"dataset_fingerprint": dataset["fingerprint"],
                             "dataset_release": dataset["dataset_release"]})
        mlflow.log_params({"seed": config.get("seed", 3407), "track": track,
                           "python_version": sys.version.split()[0], "torch_version": torch.__version__})
        try:
            yield mlflow, output
        except Exception as error:
            atomic_json(output / "failure.json", {"error": str(error), "type": type(error).__name__})
            mlflow.log_artifact(str(output / "failure.json"))
            raise


def benchmark_result(mlflow, steps: int, elapsed: float, target_steps: int) -> dict:
    throughput = steps / max(elapsed, 1e-6)
    result = {"benchmark_steps": steps, "iterations_per_second": throughput,
              "projected_wall_seconds": target_steps / max(throughput, 1e-6)}
    mlflow.log_metrics(result)
    return result
