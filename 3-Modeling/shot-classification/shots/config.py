"""Project paths and configuration for Problem 1.

`PROJECT` is the folder that contains configs/, shots/, notebooks/, features/, results/ and figures/.
"""
import os
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT / "configs" / "shots.yaml"
RESULTS = PROJECT / "results"        # CSV tables and out-of-fold predictions
FIGURES = PROJECT / "figures"        # PNG figures only


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_data_dir(cfg: dict | None = None) -> Path:
    """Folder holding labels.csv and clips/. Override with the SHOTS_DATA_DIR environment variable."""
    env = os.environ.get("SHOTS_DATA_DIR")
    if env:
        p = Path(env)
        if (p / "labels.csv").exists():
            return p
        raise FileNotFoundError(f"SHOTS_DATA_DIR={env} does not contain labels.csv")
    cfg = cfg or load_config()
    tried = []
    for rel in cfg["data"]["candidates"]:
        p = (PROJECT / rel).resolve()
        tried.append(str(p))
        if (p / "labels.csv").exists():
            return p
    raise FileNotFoundError(
        "Could not find preliminary_training/labels.csv. Set SHOTS_DATA_DIR or edit data.candidates in "
        "configs/shots.yaml. Looked in:\n  " + "\n  ".join(tried))


def feature_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return PROJECT / "features" / cfg["features"]["backbone"]
