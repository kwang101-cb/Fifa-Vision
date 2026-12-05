"""Prepare shared frame manifests, frozen source splits, and LoRA candidates."""

from __future__ import annotations

import json
from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scenedetect import ContentDetector, FrameTimecode, SceneManager, open_video

from data_prep.anime import AnimeFilter, training_source
from data_prep.balance import ShotClassifier, balance_domains
from data_prep.overlays import overlay_mask, remove_overlay
from eval.contact_sheet import contact_sheet
from s2a.runtime import ProjectData, atomic_json, config_hash, seed_everything, tracked_run


def scene_ranges(path: str, end_seconds: float | None) -> tuple[list, float]:
    video = open_video(path)
    fps = video.frame_rate
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=27.0))
    end = FrameTimecode(end_seconds, fps=fps) if end_seconds is not None else None
    manager.detect_scenes(video=video, end_time=end, show_progress=False)
    scenes = [(start.get_seconds(), stop.get_seconds()) for start, stop in manager.get_scene_list()]
    duration = video.duration.get_seconds()
    if end_seconds is not None:
        duration = min(duration, end_seconds)
    del video
    return scenes or [(0.0, duration)], fps


def extract_source(row: dict, domain: str, split: str, root: Path, config: dict,
                   anime_filter: AnimeFilter | None) -> list[dict]:
    end = min(float(row["shot_t_in_clip_s"]) - 2.0, config["real_end_seconds"]) if domain == "real" else None
    scenes, fps = scene_ranges(row["clip_path"], end)
    capture = cv2.VideoCapture(row["clip_path"])
    if not capture.isOpened():
        raise RuntimeError(f"Could not decode {row['clip_path']}")
    records = []
    try:
        for scene_index, (start, stop) in enumerate(scenes):
            if stop - start < config["minimum_scene_seconds"]:
                continue
            directory = root / "frames" / domain / row["clip_id"] / f"scene_{scene_index:03d}"
            directory.mkdir(parents=True, exist_ok=True)
            images, times = [], []
            for seconds in np.arange(start, stop - 1e-5, 1 / config["still_fps"]):
                capture.set(cv2.CAP_PROP_POS_MSEC, float(seconds) * 1000)
                ok, frame = capture.read()
                if not ok:
                    continue
                image = cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2RGB)
                images.append(image)
                times.append(float(seconds))
            if not images:
                continue
            mask = overlay_mask(images) if domain == "real" else np.zeros((540, 960), dtype=np.uint8)
            Image.fromarray(mask).save(directory / "overlay_mask.png")
            scene_records = []
            for seconds, pixels in zip(times, images):
                image = Image.fromarray(remove_overlay(pixels, mask))
                if anime_filter is not None and not anime_filter.accept(image):
                    continue
                path = directory / f"frame_{round(seconds * 1000):07d}.png"
                image.save(path)
                record = {
                    "image_path": str(path), "clip_id": row["clip_id"], "scene_index": scene_index,
                    "timestamp_s": seconds, "source_fps": fps, "domain": domain, "split": split,
                    "match_id": row.get("match_id", ""), "series": row.get("series", ""),
                    "source_group": row.get("source_group", str(row.get("match_id", ""))),
                    "source_path": row["clip_path"], "overlay_mask": str(directory / "overlay_mask.png"),
                }
                scene_records.append(record)
            atomic_json(directory / "manifest.json", {"source": row["clip_path"], "source_fps": fps,
                        "scene_index": scene_index, "start_s": start, "end_s": stop,
                        "frames": scene_records})
            records.extend(scene_records)
    finally:
        capture.release()
    return records


def prepare_data(data: ProjectData, config: dict, device) -> dict:
    seed = config.get("seed", 3407)
    seed_everything(seed)
    root = data.prepared
    root.mkdir(parents=True, exist_ok=True)
    source_state = []
    for path in list(data.real.clip_path) + list(data.anime.clip_path):
        stat = Path(path).stat()
        source_state.append((Path(path).name, stat.st_size))
    fingerprint = config_hash({"config": config, "sources": sorted(source_state)})
    ready = root / "READY.json"
    if ready.exists() and not config.get("force", False):
        previous = json.loads(ready.read_text())
        if previous["fingerprint"] != fingerprint:
            raise ValueError("Prepared dataset differs from this configuration/source snapshot. "
                             "Use a new prepared version or explicitly set force=true.")
        return previous
    with tracked_run(data, "preparation", config, "prepare-frames-and-splits") as (mlflow, output):
        matches = sorted(data.real.match_id.unique().tolist())
        selected = config.get("eval_match_ids") or random.Random(seed).sample(matches, config["eval_matches"])
        held_matches = set(map(str, selected))
        atomic_json(root / "splits.json", {"seed": seed, "held_out_match_ids": list(held_matches),
                    "anime_holdout": "episode_full sources", "split_unit": "match/source-video",
                    "dataset_release": "pilot; episode provenance requires review"})
        anime_filter = AnimeFilter(str(device))
        real_records, anime_records = [], []
        for row in data.real.to_dict("records"):
            split = "eval_pool" if str(row["match_id"]) in held_matches else "train"
            real_records.extend(extract_source(row, "real", split, root, config, None))
        # Extract held-out full episodes first. Their hashes also reject duplicate training stills.
        anime_sources = data.anime.sort_values("kind", key=lambda kinds: kinds != "episode_full")
        reference_count = 0
        for row in anime_sources.to_dict("records"):
            if row["kind"] == "episode_full":
                if reference_count >= config["anime_reference_frames"]:
                    continue
                split = "reference"
            elif training_source(row["kind"]):
                split = "train"
            else:
                continue
            records = extract_source(row, "anime", split, root, config, anime_filter)
            if split == "reference":
                remaining = config["anime_reference_frames"] - reference_count
                records = records[:remaining]
                reference_count += len(records)
            anime_records.extend(records)
        if not real_records or not anime_records:
            raise ValueError("Frame preparation produced an empty domain. Inspect source filters.")
        real, anime = pd.DataFrame(real_records), pd.DataFrame(anime_records)
        classifier = ShotClassifier(device)
        for frame in (real, anime):
            labels = classifier.label(frame.image_path.tolist(), config["clip_batch_size"])
            frame["shot_type"] = [label for label, _ in labels]
            frame["shot_score"] = [score for _, score in labels]
        real.to_csv(root / "all_real_frames.csv", index=False)
        anime.to_csv(root / "all_anime_frames.csv", index=False)
        histograms = {"real": real.groupby(["split", "shot_type"]).size().to_dict(),
                      "anime": anime.groupby(["split", "shot_type"]).size().to_dict()}
        histograms = {domain: {"/".join(key): int(value) for key, value in counts.items()}
                      for domain, counts in histograms.items()}
        atomic_json(root / "histograms.json", histograms)
        mlflow.log_artifact(str(root / "histograms.json"))
        real = real.loc[~real.shot_type.isin(["other", "abstract"])].copy()
        anime = anime.loc[~anime.shot_type.isin(["other", "abstract"])].copy()
        train_a, train_b = balance_domains(real.loc[real.split == "train"],
                                          anime.loc[anime.split == "train"], config["shot_mix"], seed)
        eval_pool = real.loc[real.split == "eval_pool"]
        clip_labels = eval_pool.groupby("clip_id").shot_type.agg(lambda group: group.value_counts().index[0])
        eval_ids = []
        for label, fraction in config["shot_mix"].items():
            candidates = clip_labels[clip_labels == label].index.tolist()
            random.Random(seed).shuffle(candidates)
            eval_ids.extend(candidates[:round(config["eval_clips"] * fraction)])
        remaining = sorted(set(clip_labels.index) - set(eval_ids))
        random.Random(seed).shuffle(remaining)
        eval_ids = (eval_ids + remaining)[:config["eval_clips"]]
        test_a = eval_pool.loc[eval_pool.clip_id.isin(eval_ids) & (eval_pool.timestamp_s >= 2)].copy()
        test_b = anime.loc[anime.split == "reference"].head(config["anime_reference_frames"])
        if len(eval_ids) != config["eval_clips"] or len(test_b) < 2:
            raise ValueError("Insufficient held-out clips or anime reference frames.")
        datasets = {"trainA": train_a, "trainB": train_b, "testA": test_a, "testB": test_b}
        balanced_histograms = {
            name: {"shot_types": frame.shot_type.value_counts().to_dict(),
                   "unique_frames": int(frame.image_path.nunique()), "sampled_frames": len(frame)}
            for name, frame in datasets.items()
        }
        atomic_json(root / "balanced_histograms.json", balanced_histograms)
        mlflow.log_artifact(str(root / "balanced_histograms.json"))
        for name, frame in datasets.items():
            frame.to_csv(root / f"{name}.csv", index=False)
            for grid in range(5):
                sample = frame.sample(min(16, len(frame)), random_state=seed + grid)
                path = output / f"{name}_grid_{grid}.png"
                contact_sheet(sample.image_path.tolist(), path)
                mlflow.log_artifact(str(path), "sample_grids")
            mlflow.log_metric(f"frames_{name}", len(frame))
        # Pilot captions describe content. The owner edits and approves candidates for full LoRA training.
        candidates = []
        limits = {"wide": 135, "medium": 105, "closeup": 45, "crowd": 15}
        for label, limit in limits.items():
            rows = train_b.loc[train_b.shot_type == label].drop_duplicates("image_path")
            for row in rows.sample(min(limit, len(rows)), random_state=seed).to_dict("records"):
                candidates.append({"image_path": row["image_path"], "shot_type": label,
                                   "caption": f"s2a_style, {classifier_description(label)}",
                                   "approved": False})
        pd.DataFrame(candidates).to_csv(root / "lora_candidates.csv", index=False)
        contact_sheet([row["image_path"] for row in candidates], output / "lora_candidates.png", 8)
        mlflow.log_artifact(str(output / "lora_candidates.png"), "curation")
        result = {"fingerprint": fingerprint, "dataset_release": "pilot", "eval_clip_ids": eval_ids,
                  "frame_counts": {name: len(frame) for name, frame in datasets.items()},
                  "anime_reference_target": config["anime_reference_frames"],
                  "anime_reference_actual": len(test_b), "prepared": str(root)}
        atomic_json(ready, result)
        mlflow.log_artifact(str(ready))
        mlflow.log_artifact(str(root / "splits.json"))
        return result


def classifier_description(label: str) -> str:
    return {"wide": "soccer pitch, soccer players, wide stadium view",
            "medium": "soccer players running on the pitch, medium view",
            "closeup": "soccer player, close-up view",
            "crowd": "spectators in a soccer stadium"}[label]
