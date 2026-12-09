"""Data behind the demo app. Nothing here trains a model or downloads anything.

Problem 1 reads the saved held-out (out-of-fold) predictions from 3-Modeling/shot-classification/results, plus the
clips and labels.csv if they are on this computer. Uploaded clips go through the deployed predictor in
../shot_goal_service.

Problem 2 reads the pre-rendered style-transfer results (videos, per-clip scores, still grids) from a local copy of
the Drive folder "1. Data/action_shots/action_shots/evaluation/part_1". Media files are never stored in the repo.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SERVICE_DIR = HERE.parent / "shot_goal_service"
ROOT = HERE.parents[1]                     # repository root (GitHub) or FinalProject (Google Drive)

sys.path.append(str(SERVICE_DIR))
import _paths  # noqa: E402,F401  (puts the modeling package "shots" on sys.path)
from shots import names as N  # noqa: E402
from shots.config import RESULTS, find_data_dir  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
# Problem 1: goal prediction
# ----------------------------------------------------------------------------------------------------------------
VIDEO_MODEL = N.MEANPOOL       # same recipe as the deployed shot_goal_service model
LSTM_MODEL = N.LSTM
LOCATION_MODEL = N.GEO_FULL
XG = N.XG

# Hand-picked examples shown first in the dropdown (any clip in the dataset can still be chosen).
FEATURED = ["POR_ESP_014_P2_55", "COL_JPN_003_P1_6", "BEL_JPN_027_P2_69", "ARG_FRA_001_P1_5"]

LABEL_COLS = ["clip_id", "clip_file", "home_team", "away_team", "season", "stage", "match_minute", "team",
              "player", "shot_type", "body_part"]


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pct(p: float) -> str:
    return "n/a" if p is None or not np.isfinite(p) else f"{100 * p:.1f}%"


def shots_data_dir() -> Path | None:
    try:
        return find_data_dir()
    except FileNotFoundError:
        return None


def load_shots() -> pd.DataFrame:
    """One row per clip: held-out predictions, outcome, shot details, and the local video path (if any)."""
    shots = pd.read_csv(RESULTS / "oof_all_models.csv")
    data_dir = shots_data_dir()
    if data_dir is not None:
        lab = pd.read_csv(data_dir / "labels.csv", usecols=lambda c: c in LABEL_COLS)
        shots = shots.merge(lab, on="clip_id", how="left")
        shots["video_path"] = [str(data_dir / f) if isinstance(f, str) and (data_dir / f).exists() else None
                               for f in shots["clip_file"]]
    else:
        shots["video_path"] = None
    for c in LABEL_COLS[1:]:
        if c not in shots:
            shots[c] = None
    return shots.set_index("clip_id", drop=False)


def base_rate(shots: pd.DataFrame) -> float:
    return float(shots["is_goal"].mean())


def video_of(shots: pd.DataFrame, clip_id: str) -> str | None:
    """Local path of the clip, or None (pandas may store a missing path as NaN)."""
    v = shots.at[clip_id, "video_path"]
    return v if isinstance(v, str) and v else None


def shot_label(shots: pd.DataFrame, clip_id: str) -> str:
    r = shots.loc[clip_id]
    outcome = "GOAL" if r.is_goal == 1 else "No goal"
    if isinstance(r.home_team, str):
        desc = f"{r.home_team} v {r.away_team} {r.season}, {r.match_minute}' · {r.player} ({r.shot_type})"
    else:
        desc = clip_id
    star = "★ " if clip_id in FEATURED else ""
    novideo = "" if video_of(shots, clip_id) else " · no video on this computer"
    return f"{star}{outcome} · {desc}{novideo}"


def shot_choices(shots: pd.DataFrame) -> list[tuple[str, str]]:
    """Featured clips first, then clips with a local video, then the rest."""
    order = sorted(shots.index, key=lambda c: (c not in FEATURED,
                                               FEATURED.index(c) if c in FEATURED else 0,
                                               video_of(shots, c) is None, c))
    return [(shot_label(shots, c), c) for c in order]


def overall_shot_table() -> str:
    t = pd.read_csv(RESULTS / "hybrid_summary_table.csv").set_index("model")
    rows = [[f"**Our video model** (deployed)", t.at[VIDEO_MODEL, "pooled ROC-AUC [95% CI]"]],
            ["Our video model, LSTM version", t.at[LSTM_MODEL, "pooled ROC-AUC [95% CI]"]],
            ["Shot location only (not video)", t.at[LOCATION_MODEL, "pooled ROC-AUC [95% CI]"]],
            ["StatsBomb xG (industry benchmark)", t.at[XG, "pooled ROC-AUC [95% CI]"]]]
    return md_table(["Predictor", "ROC-AUC on unseen matches (0.5 = coin flip)"], rows)


def shot_result_markdown(shots: pd.DataFrame, clip_id: str) -> str:
    r = shots.loc[clip_id]
    head = "### GOAL" if r.is_goal == 1 else "### No goal"
    sub = (f"{r.home_team} v {r.away_team} ({r.season} {r.stage}), minute {r.match_minute}: "
           f"{r.player}, {str(r.shot_type).lower()}, {str(r.body_part).lower()}") if isinstance(r.home_team, str) \
        else f"Clip `{clip_id}`"
    rows = [["**Our video model**", f"**{pct(r[VIDEO_MODEL])}**"],
            ["Shot location only", pct(r[LOCATION_MODEL])],
            ["StatsBomb xG", pct(r[XG])],
            ["Average shot", pct(base_rate(shots))]]
    note = ("_Every number is held-out: it comes from a model that never saw this match. "
            "The video model only looks at seconds 4.0 to 8.5 of the clip; the shot happens at 10.0 s, "
            "so the celebration at the end of the clip is never seen._")
    if not video_of(shots, clip_id):
        note += "\n\n_The video for this clip isn't on this computer (see the README to add the clips)._"
    return f"{head}\n{sub}\n\n{md_table(['Predictor', 'Chance of a goal'], rows)}\n\n{note}"


_predictor = None


def live_predict(path: str) -> dict:
    """Run the deployed model on any clip. Loads the model (and EfficientNet weights) on first use."""
    global _predictor
    if _predictor is None:
        from predictor import GoalPredictor
        _predictor = GoalPredictor()
    return _predictor.predict(path)


def upload_result_markdown(shots: pd.DataFrame, path: str) -> str:
    r = live_predict(path)
    p, prior = r["goal_probability"], r["base_rate"]
    ratio = p / prior
    vs = "higher than" if ratio > 1.5 else "lower than" if ratio < 0.67 else "about the same as"
    md = (f"### Our video model says: {pct(p)} chance of a goal\n"
          f"That's {vs} an average shot in our data ({pct(prior)}).\n\n"
          "_This model is close to chance on unseen matches (ROC-AUC about 0.55), so treat the number as a rough "
          "signal. The clip must look like our training clips: about 13 s long, with the shot at 10.0 s._")
    stem = Path(path).stem
    if stem in shots.index:
        md += (f"\n\n**Note:** `{stem}` is in our dataset, so the saved model was trained on it and this number is "
               f"optimistic. Its honest held-out prediction is **{pct(shots.at[stem, VIDEO_MODEL])}**.")
    return md


# ----------------------------------------------------------------------------------------------------------------
# Problem 2: soccer-to-anime style transfer (pre-rendered results)
# ----------------------------------------------------------------------------------------------------------------
METHODS = [("identity", "Original footage"), ("cyclegan", "CycleGAN"),
           ("diffusion_base", "Anime model, no LoRA"), ("diffusion_lora", "Anime model + LoRA")]
CLIP_RE = re.compile(r"^part1_(\d+)_(.+)_(\d{6})_(\d{6})$")


def anime_dir() -> tuple[Path | None, list[Path]]:
    """Local copy of the Drive folder evaluation/part_1. Override with ANIME_RESULTS_DIR."""
    env = os.environ.get("ANIME_RESULTS_DIR")
    candidates = [Path(env)] if env else [
        ROOT / "1. Data" / "action_shots" / "action_shots" / "evaluation" / "part_1",   # Drive for desktop
        ROOT / "Raw_Data" / "action_shots_eval" / "part_1",                              # repo (git-ignored)
        ROOT / "RawData" / "action_shots" / "evaluation" / "part_1",                   # downloaded diagnostics
    ]
    for p in candidates:
        if (p / "per_clip_metrics.csv").exists():
            return p, candidates
    return None, candidates


def heldout_anime_table() -> str:
    t = pd.read_csv(ROOT / "3-Modeling/style-transfer/results/heldout_metrics.csv")
    rows = [[r.label, f"{r.kid:.4f}", f"{r.pose_pck:.2f}", f"{r.dino:.2f}",
             "n/a" if pd.isna(r.model_seconds_per_frame) else f"{r.model_seconds_per_frame:.2f}"]
            for r in t.itertuples()]
    return md_table(["Method", "How anime it looks (KID, lower = more anime)", "Player poses kept (PCK, higher = better)",
                     "Scene kept (DINO, higher = better)", "Seconds per frame (GPU)"], rows)


def load_anime(d: Path) -> pd.DataFrame:
    per = pd.read_csv(d / "per_clip_metrics.csv")
    per["score_in_aggregate"] = per["score_in_aggregate"].astype(str).str.lower() == "true"
    return per


def anime_video(d: Path, clip_id: str) -> str | None:
    p = d / "videos" / f"{clip_id}.mp4"
    return str(p) if p.exists() else None


def anime_choices(d: Path, per: pd.DataFrame) -> list[tuple[str, str]]:
    clips = sorted(per["clip_id"].unique(), key=lambda c: (anime_video(d, c) is None, c))
    out = []
    for c in clips:
        m = CLIP_RE.match(c)
        secs = int(m.group(4)) - int(m.group(3)) if m else None
        label = f"Clip {int(m.group(1)):02d} · {secs} s" if m else c
        if not per.loc[per.clip_id == c, "score_in_aggregate"].all():
            label += " · duplicate window, not in the overall scores"
        if anime_video(d, c) is None:
            label += " · no video on this computer"
        out.append((label, c))
    return out


def anime_clip_markdown(per: pd.DataFrame, clip_id: str) -> str:
    sub = per[per.clip_id == clip_id].set_index("method")
    rows = []
    for key, name in METHODS:
        if key not in sub.index:
            continue
        s = sub.loc[key]
        pck = s["pose_pck_0.1"]
        rows.append([name, f"{s.kid:.3f}", "n/a" if pd.isna(pck) else f"{pck:.2f}", f"{s.dino_similarity:.2f}",
                     f"{s.output_warping_error:.3f}"])
    m = CLIP_RE.match(clip_id)
    src = (f"Source: [YouTube {m.group(2)}](https://www.youtube.com/watch?v={m.group(2)}&t={int(m.group(3))}s), "
           f"seconds {int(m.group(3))} to {int(m.group(4))}.") if m else ""
    return ("**This clip's scores.** One clip is a small sample, so these move around more than the overall "
            "table. KID: how anime it looks (lower = more anime) · PCK: player poses kept · DINO: scene kept · "
            "Flicker: frame-to-frame jitter (lower = smoother).\n\n"
            + md_table(["Method", "KID ↓", "PCK ↑", "DINO ↑", "Flicker ↓"], rows)
            + f"\n\n{src}")


def anime_stills(d: Path, clip_id: str) -> list[tuple[str, str]]:
    out = []
    for prefix, caption in [("cycle", "Original | CycleGAN"), ("diffusion", "Original | no LoRA | + LoRA")]:
        p = d / "review" / f"{prefix}_{clip_id}.png"
        if p.exists():
            out.append((str(p), caption))
    return out
