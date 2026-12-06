"""Load clip labels and cached video features, build the match-grouped folds, add pre-shot geometry."""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .config import feature_dir, find_data_dir, load_config

# Columns that describe what happened AFTER the shot. They must never be model inputs.
LEAK_COLUMNS = {"outcome", "on_target", "end_x", "end_y", "end_z", "xg", "pass_recipient", "is_goal", "is_shootout"}


@dataclass
class ShotData:
    d: pd.DataFrame                 # one row per clip (labels + metadata), same order as X
    X: np.ndarray                   # (n_clips, n_frames, 1280) cached frozen-CNN features
    y: np.ndarray                   # is_goal as 0/1
    groups: np.ndarray              # match_id
    folds: list                     # [(train_idx, test_idx), ...] from GroupKFold by match
    match_name: dict                # match_id -> readable name
    cfg: dict
    geo_cols: list = field(default_factory=list)

    @property
    def V(self) -> np.ndarray:
        """Mean-pooled video features, (n_clips, 1280)."""
        return self.X.mean(1)

    @property
    def xg(self) -> np.ndarray:
        """StatsBomb xG. Comparison baseline ONLY; never a model input."""
        return self.d.xg.values

    @property
    def fold_id(self) -> np.ndarray:
        fid = np.zeros(len(self.d), int)
        for k, (_, te) in enumerate(self.folds):
            fid[te] = k
        return fid


def load_shot_data(cfg: dict | None = None, verbose: bool = True) -> ShotData:
    cfg = cfg or load_config()
    data_dir, feat = find_data_dir(cfg), feature_dir(cfg)
    lab = pd.read_csv(data_dir / "labels.csv")
    lab["is_goal"] = lab["is_goal"].astype(bool)
    lab["is_shootout"] = lab["is_shootout"].astype(bool)
    lab = lab[(lab.status == "ok") & (~lab.is_shootout)].copy()
    lab["on_disk"] = lab.clip_file.apply(lambda p: (data_dir / p).exists())
    lab["cached"] = lab.clip_id.apply(lambda c: (feat / f"{c}.npy").exists())

    if verbose:
        print(f"data folder: {data_dir}")
        print(f"labelled rows (ok, no shootouts): {len(lab)}")
        print(f"clips on disk: {int(lab.on_disk.sum())} | missing from clips/: {int((~lab.on_disk).sum())}")
        print(f"clips with cached features: {int(lab.cached.sum())}")
        print("on disk but not cached:", lab[lab.on_disk & ~lab.cached].clip_id.tolist())
        meta = json.load(open(feat / "_meta.json"))
        print("extraction meta:", {k: v for k, v in meta.items() if k != "missing_clip_ids"})

    d = lab[lab.cached].reset_index(drop=True)
    X = np.stack([np.load(feat / f"{c}.npy") for c in d.clip_id])
    y = d.is_goal.astype(int).values
    groups = d.match_id.values
    ts = np.linspace(cfg["features"]["t_start_s"], 10.0 - cfg["features"]["leak_cutoff_s"], cfg["features"]["n_frames"])
    assert ts.max() <= 8.5 + 1e-9, "sampled frame after the leakage cutoff"
    assert np.isfinite(X).all(), "non-finite cached features"
    if verbose:
        print(f"\nfeature tensor: {X.shape} | dtype {X.dtype}")
        print(f"used {len(d)} clips, {int(y.sum())} goals ({100 * y.mean():.1f}%), {len(set(groups))} matches")
        print("sampled times (s):", np.round(ts, 2), "| max =", ts.max(), "<= cutoff 8.5")

    folds = list(GroupKFold(n_splits=cfg["cv"]["n_folds"]).split(X, y, groups))
    for tr, te in folds:
        assert set(groups[tr]).isdisjoint(set(groups[te])), "match leakage between train and test"
    assert sorted(np.concatenate([te for _, te in folds])) == list(range(len(d))), "every clip must be tested once"
    mname = dict(zip(d.match_id, d.clip_id.str.extract(r"^([A-Z]{3}_[A-Z]{3})")[0]))
    return ShotData(d=d, X=X, y=y, groups=groups, folds=folds, match_name=mname, cfg=cfg)


def fold_table(sd: ShotData) -> pd.DataFrame:
    rows = []
    for k, (tr, te) in enumerate(sd.folds, 1):
        rows.append({"fold": k, "n_train": len(tr), "n_test": len(te), "goals_train": int(sd.y[tr].sum()),
                     "goals_test": int(sd.y[te].sum()), "test_goal_rate_%": round(100 * sd.y[te].mean(), 1),
                     "test matches": ", ".join(sorted(sd.match_name[g] for g in set(sd.groups[te])))})
    return pd.DataFrame(rows).set_index("fold")


def baseline_geometry(d: pd.DataFrame) -> np.ndarray:
    """Two features for the simple baseline: log distance to goal centre and goal-mouth angle (radians)."""
    dx, dy = 120.0 - d.x.values, d.y.values - 40.0
    dist = np.hypot(dx, dy)
    ang = np.abs(np.arctan2(dy + 4, dx) - np.arctan2(dy - 4, dx))
    return np.c_[np.log(dist), ang]


def add_geometry(sd: ShotData, verbose: bool = True) -> list:
    """Add pre-shot geometry/context columns to sd.d (StatsBomb event data; NOT derived from pixels)."""
    d, g = sd.d, sd.cfg["geometry_inputs"]
    dx, dy = 120.0 - d.x.values, d.y.values - 40.0
    d["distance"] = np.hypot(dx, dy)
    d["angle_deg"] = np.degrees(np.abs(np.arctan2(dy + 4.0, dx) - np.arctan2(dy - 4.0, dx)))
    for c in g["boolean"]:
        d[c] = d[c].fillna(False).astype(int)
    sd.geo_cols = g["numeric"] + g["boolean"] + g["categorical"]
    assert not (set(sd.geo_cols) & LEAK_COLUMNS), "a leaking column is in the geometry feature list"
    if verbose:
        print("geometry/context inputs:", sd.geo_cols)
        print("excluded as inputs:", sorted(LEAK_COLUMNS - {"is_goal", "is_shootout"}), "(xg is only a comparison baseline)")
        print("missing values in inputs:", int(d[sd.geo_cols].isna().sum().sum()))
        for c in g["categorical"]:
            print(f"  {c}: {d[c].nunique()} levels")
    return sd.geo_cols
