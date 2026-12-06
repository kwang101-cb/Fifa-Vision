"""Parallel CPU decode on local scratch, resumable source commits, batched publish."""

import json
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np
from PIL import Image
from scenedetect import ContentDetector, FrameTimecode, SceneManager, open_video

from data_prep.overlays import overlay_mask, remove_overlay
from s2a.runtime import atomic_json, config_hash


def scene_ranges(path, end_seconds, config):
    video = open_video(path)
    fps = video.frame_rate
    duration = video.duration.get_seconds()
    duration = min(duration, end_seconds) if end_seconds is not None else duration
    manager = SceneManager()
    manager.auto_downscale = False
    manager.downscale = config.get("scene_downscale", 4)
    manager.add_detector(ContentDetector(threshold=27.0))
    manager.detect_scenes(video=video, end_time=FrameTimecode(duration, fps=fps),
                          frame_skip=config.get("scene_frame_skip", 2), show_progress=False)
    scenes = [(start.get_seconds(), min(stop.get_seconds(), duration))
              for start, stop in manager.get_scene_list()]
    return scenes or [(0.0, duration)], fps, duration


def source_signature(row, domain, split, config):
    path = Path(row["clip_path"])
    stat = path.stat()
    keys = ("still_fps", "real_end_seconds", "minimum_scene_seconds", "scene_downscale",
            "scene_frame_skip", "anime_max_frames_per_video", "anime_reference_max_frames_per_video",
            "anime_reference_frames", "anime_max_seconds", "seed", "shot_mix")
    return config_hash({"revision": 2, "path": str(path), "size": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns, "domain": domain, "split": split,
                        "shot_t_in_clip_s": row.get("shot_t_in_clip_s"),
                        "config": {key: config.get(key) for key in keys}})


def cache_path(root, domain, clip_id):
    return root / "source_cache" / domain / f"{clip_id}.json"


def read_cache(path, signature):
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    records = value.get("records", [])
    if value.get("signature") != signature:
        return None
    if any(not Path(row["image_path"]).is_file() or not Path(row["overlay_mask"]).is_file()
           for row in records):
        return None
    return records


def legacy_real_records(row, split, root, config):
    """Adopt the old pilot's fully committed, leakage-safe soccer scenes only."""
    if config.get("force") or config["still_fps"] != 1 or config["real_end_seconds"] != 8:
        return None
    directory = root / "frames" / "real" / row["clip_id"]
    manifests = sorted(directory.glob("scene_*/manifest.json"))
    if not manifests:
        return None
    records, maximum_end = [], 0.0
    end = min(float(row["shot_t_in_clip_s"]) - 2, config["real_end_seconds"])
    try:
        for path in manifests:
            scene = json.loads(path.read_text())
            if scene["source"] != row["clip_path"] or scene["end_s"] > end + .05:
                return None
            maximum_end = max(maximum_end, scene["end_s"])
            for record in scene["frames"]:
                image = Path(record["image_path"])
                if (record["timestamp_s"] > end or record["split"] != split
                        or not image.is_file() or image.stat().st_size == 0):
                    return None
                records.append(record)
        if maximum_end < end - .05 or not records:
            return None  # Last scene may still have been in flight when the old job stopped.
        return records
    except (KeyError, ValueError, OSError):
        return None


def extract_video(item, root, scratch, config):
    """Worker: stage source once, scan smaller frames, decode sequentially, write locally."""
    started = time.perf_counter()
    row, domain, split = item
    clip_id = row["clip_id"]
    signature = source_signature(row, domain, split, config)
    marker = cache_path(root, domain, clip_id)
    cached = None if config.get("force") else read_cache(marker, signature)
    payload = {"row": row, "domain": domain, "split": split, "signature": signature,
               "marker": marker, "cached": cached is not None, "legacy_reused": False,
               "timing": {}}
    if cached is not None:
        return {**payload, "records": cached, "local_root": None,
                "timing": {"worker_seconds": time.perf_counter() - started}}
    local = Path(tempfile.mkdtemp(prefix=f"{domain}-", dir=scratch))
    payload["local_root"] = local
    before = time.perf_counter()
    legacy = legacy_real_records(row, split, root, config) if domain == "real" else None
    if legacy:
        def stage(record):
            image = local / Path(record["image_path"]).relative_to(root / "frames" / domain / clip_id)
            image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(record["image_path"], image)
            return {**record, "_local_path": str(image)}
        # The outer video pool already provides the concurrency for these small clips.
        payload["records"] = [stage(record) for record in legacy]
        payload["legacy_reused"] = True
        payload["timing"] = {"stage_seconds": time.perf_counter() - before,
                             "worker_seconds": time.perf_counter() - started}
        return payload
    source = local / ("source" + Path(row["clip_path"]).suffix)
    shutil.copyfile(row["clip_path"], source)
    payload["timing"]["stage_seconds"] = time.perf_counter() - before
    max_frames = None
    end = min(float(row["shot_t_in_clip_s"]) - 2, config["real_end_seconds"]) if domain == "real" else None
    if domain == "anime":
        key = "anime_reference_max_frames_per_video" if split == "reference" else "anime_max_frames_per_video"
        max_frames = int(config.get(key, 1500 if split == "reference" else 256))
        end = max_frames / config["still_fps"]
        if split != "reference":
            end = min(end, config.get("anime_max_seconds", 180))
    before = time.perf_counter()
    scenes, fps, duration = scene_ranges(str(source), end, config)
    payload["timing"]["scene_seconds"] = time.perf_counter() - before
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not decode {row['clip_path']}")
    records, metadata = [], []
    decode_seconds, overlay_seconds, encode_seconds = 0.0, 0.0, 0.0
    position = 0
    try:
        for scene_index, (start, stop) in enumerate(scenes):
            if stop - start < config["minimum_scene_seconds"]:
                continue
            if max_frames is not None and len(records) >= max_frames:
                break
            directory = local / f"scene_{scene_index:03d}"
            directory.mkdir()
            destination = root / "frames" / domain / clip_id / directory.name
            images, times = [], []
            before = time.perf_counter()
            for seconds in np.arange(start, stop - 1e-5, 1 / config["still_fps"]):
                if max_frames is not None and len(records) + len(images) >= max_frames:
                    break
                target = round(float(seconds) * fps)
                while position < target:
                    if not capture.grab():
                        break
                    position += 1
                ok, frame = capture.read()
                position += 1
                if not ok:
                    break
                images.append(cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2RGB))
                times.append(float(seconds))
            decode_seconds += time.perf_counter() - before
            if not images:
                continue
            before = time.perf_counter()
            mask = overlay_mask(images) if domain == "real" else np.zeros((540, 960), dtype=np.uint8)
            cleaned = [remove_overlay(image, mask) for image in images] if domain == "real" else images
            overlay_seconds += time.perf_counter() - before
            before = time.perf_counter()
            Image.fromarray(mask).save(directory / "overlay_mask.png", compress_level=1)
            for seconds, pixels in zip(times, cleaned):
                name = f"frame_{round(seconds * 1000):07d}.png"
                Image.fromarray(pixels).save(directory / name, compress_level=1)
                records.append({"image_path": str(destination / name), "_local_path": str(directory / name),
                                "clip_id": clip_id, "scene_index": scene_index, "timestamp_s": seconds,
                                "source_fps": fps, "domain": domain, "split": split,
                                "match_id": row.get("match_id", ""), "series": row.get("series", ""),
                                "source_group": row.get("source_group", str(row.get("match_id", ""))),
                                "source_path": row["clip_path"], "overlay_mask": str(destination / "overlay_mask.png")})
            metadata.append({"scene_index": scene_index, "start_s": start, "end_s": stop,
                             "source_fps": fps, "source": row["clip_path"]})
            encode_seconds += time.perf_counter() - before
    finally:
        capture.release()
    payload["records"], payload["scenes"] = records, metadata
    payload["timing"].update({"decode_seconds": decode_seconds, "overlay_seconds": overlay_seconds,
                              "encode_seconds": encode_seconds, "worker_seconds": time.perf_counter() - started})
    payload["duration_s"] = duration
    return payload


def publish_video(payload, records, io_pool):
    """Publish only accepted frames. The source marker commits the complete video last."""
    before = time.perf_counter()
    records = [{key: value for key, value in row.items() if not key.startswith("_")} for row in records]
    if not payload["cached"] and not payload["legacy_reused"]:
        tasks = []
        local = payload["local_root"]
        for scene in payload["scenes"]:
            selected = [row for row in records if row["scene_index"] == scene["scene_index"]]
            if not selected:
                continue
            directory = Path(selected[0]["image_path"]).parent
            directory.mkdir(parents=True, exist_ok=True)
            source_directory = local / f"scene_{scene['scene_index']:03d}"
            for row in selected:
                tasks.append(io_pool.submit(shutil.copyfile, source_directory / Path(row["image_path"]).name,
                                            row["image_path"]))
            tasks.append(io_pool.submit(shutil.copyfile, source_directory / "overlay_mask.png",
                                        directory / "overlay_mask.png"))
        # A failed copy prevents the completion marker from being written.
        for task in tasks:
            task.result()
        for scene in payload["scenes"]:
            selected = [row for row in records if row["scene_index"] == scene["scene_index"]]
            if selected:
                atomic_json(Path(selected[0]["image_path"]).parent / "manifest.json", {**scene, "frames": selected})
    if not payload["cached"]:
        atomic_json(payload["marker"], {"signature": payload["signature"], "records": records,
                                        "legacy_reused": payload["legacy_reused"]})
    payload["timing"]["publish_seconds"] = time.perf_counter() - before
    if payload["local_root"]:
        shutil.rmtree(payload["local_root"])
    return records
