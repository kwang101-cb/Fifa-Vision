"""Train the final deployable model on ALL clips and save it.

Model: mean-pool of the 16 frozen EfficientNet-B0 frame vectors -> standardise -> class-weighted logistic
regression, then prior-corrected back to the training goal rate (same recipe as the 'challenger' in
3. Modeling/notebooks/01_video_models.ipynb). C is picked by match-grouped CV on all clips.

Usage:  python train_final.py
Needs the cached features in 3. Modeling/features/ and labels.csv (see 3. Modeling/README.md).
"""
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import _paths
from shots.data import load_shot_data


def main():
    sd = load_shot_data()
    cfg, y, g = sd.cfg, sd.y, sd.groups
    P = sd.X.mean(1)                                   # (n_clips, 1280)
    grid = cfg["video_models"]["challenger_c_grid"]

    best, best_c = -1.0, grid[0]
    cv = GroupKFold(n_splits=cfg["cv"]["n_folds"])
    for C in grid:
        oof = np.zeros(len(y))
        for a, b in cv.split(P, y, g):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
            oof[b] = m.fit(P[a], y[a]).predict_proba(P[b])[:, 1]
        ap = average_precision_score(y, oof)
        print(f"C={C:<8} grouped-CV AP={ap:.3f}")
        if ap > best:
            best, best_c = ap, C

    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, class_weight="balanced", max_iter=3000)).fit(P, y)
    artifact = {
        "pipeline": pipe,
        "prior": float(y.mean()),                      # goal rate used for prior correction
        "C": best_c,
        "features": cfg["features"],                   # backbone, n_frames, window, image size
        "n_train": int(len(y)),
        "n_goals": int(y.sum()),
        "cv_ap": float(best),
    }
    _paths.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(artifact, _paths.MODEL_PATH)
    json.dump({k: v for k, v in artifact.items() if k != "pipeline"},
              open(_paths.MODEL_DIR / "model_card.json", "w"), indent=1)
    print(f"saved {_paths.MODEL_PATH} (C={best_c}, n={len(y)}, goals={int(y.sum())})")


if __name__ == "__main__":
    main()
