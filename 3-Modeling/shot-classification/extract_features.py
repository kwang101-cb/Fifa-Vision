"""Step 1: cache frozen-backbone frame features for each clip.

For each clip on disk, sample N frames evenly spaced in [T_START, T_END] seconds, where
T_END = shot_t_in_clip_s - 1.5 (= 8.5 s). No frame after T_END is ever decoded
(decoding stops at the last sampled frame, and an assert guards the timestamps).

Usage:
  python extract_features.py --limit 5            # validate on 5 clips
  python extract_features.py                      # all clips on disk (skips cached)
"""
import argparse, os, sys, time, json
import numpy as np, pandas as pd, cv2, torch, torchvision
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "1. Data", "preliminary_training")
OUT = os.path.join(HERE, "features")
N_FRAMES, T_START, LEAK_CUTOFF_S, SIZE = 16, 4.0, 1.5, 224

def build_backbone(name):
    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        m = models.efficientnet_b0(weights=w); m.classifier = torch.nn.Identity()   # -> 1280-d
    elif name == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2
        m = models.resnet50(weights=w); m.fc = torch.nn.Identity()                  # -> 2048-d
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
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = [int(round(t * fps)) for t in ts]; need = {}
    for k, i in enumerate(idx): need.setdefault(i, []).append(k)
    frames = [None] * len(ts); last = max(idx); i = 0
    while i <= last:
        if i in need:
            ok, fr = cap.read()
            if not ok: break
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            for k in need[i]: frames[k] = rgb
        else:
            if not cap.grab(): break
        i += 1
    cap.release()
    if any(f is None for f in frames): return None, idx
    return frames, idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    out_dir = os.path.join(OUT, a.backbone); os.makedirs(out_dir, exist_ok=True)

    lab = pd.read_csv(os.path.join(DATA, "labels.csv"))
    lab = lab[(lab.status == "ok") & (~lab.is_shootout.astype(bool))]
    lab["on_disk"] = lab.clip_file.apply(lambda p: os.path.exists(os.path.join(DATA, p)))
    missing = lab[~lab.on_disk].clip_id.tolist()
    todo = lab[lab.on_disk]
    if a.limit: todo = todo.head(a.limit)
    print(f"labelled rows {len(lab)} | on disk {int(lab.on_disk.sum())} | missing {len(missing)} | processing {len(todo)}", flush=True)

    model, tf = build_backbone(a.backbone)
    mean = torch.tensor(tf.mean).view(3, 1, 1); std = torch.tensor(tf.std).view(3, 1, 1)
    failed, t0 = [], time.time()
    for n, r in enumerate(todo.itertuples(), 1):
        dst = os.path.join(out_dir, f"{r.clip_id}.npy")
        if os.path.exists(dst): continue
        ts = frame_times(r.shot_t_in_clip_s)
        frames, idx = read_frames(os.path.join(DATA, r.clip_file), ts)
        if frames is None: failed.append(r.clip_id); print("FAILED", r.clip_id, flush=True); continue
        x = torch.stack([torch.from_numpy(cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA)).permute(2, 0, 1) for f in frames]).float() / 255.0
        x = (x - mean) / std
        with torch.no_grad():
            feats = torch.cat([model(x[i:i + a.batch]) for i in range(0, len(x), a.batch)]).numpy().astype(np.float32)
        np.save(dst, feats)
        if n % 10 == 0 or a.limit:
            print(f"[{n}/{len(todo)}] {r.clip_id} feats {feats.shape} frame_idx {idx[0]}..{idx[-1]} (<= {int(round((r.shot_t_in_clip_s-LEAK_CUTOFF_S)*30))}) "
                  f"{(time.time()-t0)/n:.1f}s/clip", flush=True)
    json.dump({"backbone": a.backbone, "n_frames": N_FRAMES, "t_start": T_START, "t_end": "shot_t - 1.5",
               "missing_clip_ids": missing, "failed": failed}, open(os.path.join(out_dir, "_meta.json"), "w"), indent=1)
    print("done. failed:", failed, "| elapsed", round(time.time() - t0), "s")

if __name__ == "__main__":
    main()
