"""Inference: video clip -> goal probability.

    from predictor import GoalPredictor
    p = GoalPredictor()
    p.predict("clip.mp4")            # clip is 13 s long, shot at 10.0 s

Leakage guard: only frames from 4.0 s to 8.5 s of the clip are ever decoded (shot time - 1.5 s). The caller
cannot change this; if a clip is shorter than 8.5 s a ValueError is raised.
"""
import importlib.util

import cv2
import joblib
import numpy as np
import torch

import _paths
from shots.config import PROJECT
from shots.metrics import prior_correct

_spec = importlib.util.spec_from_file_location("extract00", PROJECT / "notebooks" / "00_extract_features.py")
_ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ext)           # reuse the exact frame sampler + backbone used for training

SHOT_T = 10.0                            # shot time in every clip (clip format is fixed)


class GoalPredictor:
    def __init__(self, model_path=_paths.MODEL_PATH):
        art = joblib.load(model_path)
        self.pipe, self.prior = art["pipeline"], art["prior"]
        self.feat_cfg = art["features"]
        self.backbone, tf = _ext.build_backbone(self.feat_cfg["backbone"])
        self.mean = torch.tensor(tf.mean).view(3, 1, 1)
        self.std = torch.tensor(tf.std).view(3, 1, 1)

    def features(self, clip_path):
        size = self.feat_cfg["image_size"]
        ts = _ext.frame_times(SHOT_T)                       # asserts t <= 8.5 s
        frames, _ = _ext.read_frames(clip_path, ts)
        if frames is None:
            raise ValueError("Clip could not be read up to 8.5 s (too short or corrupt).")
        x = torch.stack([torch.from_numpy(cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)
                         for f in frames]).float() / 255.0
        x = (x - self.mean) / self.std
        with torch.no_grad():
            return self.backbone(x).numpy().astype(np.float32)   # (16, 1280)

    def predict(self, clip_path) -> dict:
        f = self.features(clip_path).mean(0, keepdims=True)
        p = float(prior_correct(self.pipe.predict_proba(f)[:, 1], self.prior)[0])
        return {"goal_probability": p, "base_rate": self.prior, "relative_to_base_rate": p / self.prior}
