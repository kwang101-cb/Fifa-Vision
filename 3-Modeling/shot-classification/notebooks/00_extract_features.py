"""Step 0: cache frozen-backbone frame features for each clip.

For each clip on disk, sample N frames evenly spaced in [t_start, shot_t - 1.5 s] (= [4.0 s, 8.5 s]).
No frame after the cutoff is ever decoded (decoding stops at the last sampled frame, and an assert guards the
timestamps). Frames are resized to 224x224, passed through a frozen ImageNet backbone, and saved as one
(16, 1280) array per clip in features/<backbone>/<clip_id>.npy. Clips that are already cached are skipped.

Settings (frames, window, backbone) come from configs/shots.yaml.

Usage (from the project folder):
  python notebooks/00_extract_features.py --limit 5     # validate on 5 clips
  python notebooks/00_extract_features.py               # all clips on disk
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import models

from shots.config import feature_dir, find_data_dir, load_config

CFG = load_config()
F = CFG["features"]
N_FRAMES, T_START, LEAK_CUTOFF_S, SIZE = F["n_frames"], F["t_start_s"], F["leak_cutoff_s"], F["image_size"]


def build_backbone(name):
    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        m = models.efficientnet_b0(weights=w)
        m.classifier = torch.nn.Identity()          # -> 1280-d
    elif name == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2
        m = models.resnet50(weights=w)
        m.fc = torch.nn.Identity()                  # -> 2048-d
    else:
        raise ValueError(name)
    return m.eval(), w.transforms()


def frame_times(shot_t):
    t_end = shot_t - LEAK_CUTOFF_S
    ts = np.linspace(T_START, t_end, N_FRAMES)
    assert ts.max() <= t_end + 1e-9, "leakage: sampled time after cutoff"
    return ts


def read_frames(path, ts):
    """Sequential decode; stops right after the last needed frame (never reads past the cutoff)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = [int(round(t * fps)) for t in ts]
    need = {}
    for k, i in enumerate(idx):
        need.setdefault(i, []).append(k)
    frames = [None] * len(ts)
    last, i = max(idx), 0
    while i <= last:
        if i in need:
            ok, fr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            for k in need[i]:
                frames[k] = rgb
        else:
            if not cap.grab():
                break
        i += 1
    cap.release()
    if any(f is None for f in frames):
        return None, idx
    return frames, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=F["backbone"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    data_dir = find_data_dir(CFG)
    cfg_b = {**CFG, "features": {**F, "backbone": a.backbone}}
    out_dir = feature_dir(cfg_b)
    out_dir.mkdir(parents=True, exist_ok=True)

    lab = pd.read_csv(data_dir / "labels.csv")
    lab = lab[(lab.status == "ok") & (~lab.is_shootout.astype(bool))]
    lab["on_disk"] = lab.clip_file.apply(lambda p: (data_dir / p).exists())
    missing = lab[~lab.on_disk].clip_id.tolist()
    todo = lab[lab.on_disk]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"labelled rows {len(lab)} | on disk {int(lab.on_disk.sum())} | missing {len(missing)} | processing {len(todo)}", flush=True)

    model, tf = build_backbone(a.backbone)
    mean = torch.tensor(tf.mean).view(3, 1, 1)
    std = torch.tensor(tf.std).view(3, 1, 1)
    failed, t0 = [], time.time()
    for n, r in enumerate(todo.itertuples(), 1):
        dst = out_dir / f"{r.clip_id}.npy"
        if dst.exists():
            continue
        ts = frame_times(r.shot_t_in_clip_s)
        frames, idx = read_frames(data_dir / r.clip_file, ts)
        if frames is None:
            failed.append(r.clip_id)
            print("FAILED", r.clip_id, flush=True)
            continue
        x = torch.stack([torch.from_numpy(cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)
                         for f in frames]).float() / 255.0
        x = (x - mean) / std
        with torch.no_grad():
            feats = torch.cat([model(x[i:i + a.batch]) for i in range(0, len(x), a.batch)]).numpy().astype(np.float32)
        np.save(dst, feats)
        if n % 10 == 0 or a.limit:
            print(f"[{n}/{len(todo)}] {r.clip_id} feats {feats.shape} frame_idx {idx[0]}..{idx[-1]} "
                  f"(<= {int(round((r.shot_t_in_clip_s - LEAK_CUTOFF_S) * 30))}) {(time.time() - t0) / n:.1f}s/clip", flush=True)
    json.dump({"backbone": a.backbone, "n_frames": N_FRAMES, "t_start": T_START, "t_end": "shot_t - 1.5",
               "missing_clip_ids": missing, "failed": failed}, open(out_dir / "_meta.json", "w"), indent=1)
    print("done. failed:", failed, "| elapsed", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
