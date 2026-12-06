"""Continuous owner-selected action-shot evaluation, staged locally and cached per clip."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import hashlib
import math
import shutil
import subprocess
import tempfile
import time
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch

from data_prep.overlays import overlay_mask, remove_overlay, restore_overlay
from eval.metrics import EvaluationModels, polynomial_kid, pose_counts
from s2a.predict import CYCLE_RUN, LORA_RUN, CyclePredictor, DiffusionPredictor, paired_grid, video_sample_indices
from s2a.runtime import PROJECT, atomic_json, config_hash, manifest, seed_everything, tracked_run


DEFAULT_MANIFEST = "/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/user_inputs/action_shots/part_1/manifest.csv"


def load_action_manifest(environment, input_manifest=None):
    """Resolve the same verified clips to local files or Volume files."""
    path = Path(input_manifest or (DEFAULT_MANIFEST if environment == "databricks"
                else PROJECT.parents[1] / "RawData/action_shots/manifest.csv")).expanduser()
    source = pd.read_csv(path)
    if source.empty or not source.uploaded_verified.astype(str).str.lower().isin({"true", "1"}).all():
        raise ValueError("Action manifest must contain only verified uploaded clips")
    source["clip_path"] = source.volume_path if environment == "databricks" else source.filename.map(
        lambda filename: str(path.parent / filename))
    source["score_in_aggregate"] = source.score_in_aggregate.astype(str).str.lower().isin({"true", "1"})
    return source


def scene_labels(images, fps):
    from scenedetect import ContentDetector
    detector = ContentDetector(threshold=27.0, min_scene_len=max(1, round(fps / 4)))
    cuts = []
    for index, image in enumerate(images):
        cuts.extend(detector.process_frame(index, np.ascontiguousarray(np.asarray(image)[:, :, ::-1])))
    cuts.extend(detector.post_process(len(images) - 1))
    return np.searchsorted(sorted(set(cuts)), np.arange(len(images)), side="right")


def extract_continuous(source, destination, duration, fps):
    destination.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    indices = video_sample_indices(source_fps, 0, duration, fps)
    wanted, decoded = set(indices), {}
    current = 0
    try:
        while current <= max(indices):
            ok, frame = capture.read()
            if not ok:
                break
            if current in wanted:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Broadcast source is 16:9; use the common evaluation pixel grid.
                decoded[current] = Image.fromarray(cv2.resize(rgb, (960, 540)))
            current += 1
    finally:
        capture.release()
    actual = [index for index in indices if index in decoded]
    if len(actual) < len(indices) - 1:
        raise ValueError(f"Source interval truncated: {len(actual)} of {len(indices)} requested frames")
    raw = [decoded[index] for index in actual]
    scenes = scene_labels(raw, fps)
    masks = {}
    for scene in sorted(set(scenes)):
        samples = [np.asarray(image) for image, label in zip(raw, scenes) if label == scene][:16]
        masks[int(scene)] = overlay_mask(samples) if len(samples) > 1 else np.zeros((540, 960), np.uint8)
        Image.fromarray(masks[int(scene)]).save(destination / f"overlay_mask_{int(scene):03d}.png")
    clean = [Image.fromarray(remove_overlay(np.asarray(image), masks[int(scene)])) for image, scene in zip(raw, scenes)]
    for folder, images in (("source_frames", raw), ("input_frames", clean)):
        (destination / folder).mkdir()
        for index, image in enumerate(images):
            image.save(destination / folder / f"{index:05d}.png")
    frames = pd.DataFrame({"frame_index": range(len(raw)), "source_frame_index": actual,
                           "timestamp_s": [index / source_fps for index in actual], "scene_index": scenes,
                           "image_path": [str(destination / "input_frames" / f"{i:05d}.png") for i in range(len(raw))]})
    return raw, clean, masks, frames


def render_outputs(local_source, directory, raw, clean_outputs, masks, scenes, fps):
    import imageio_ffmpeg
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    output_fps = fps * 2
    writers = {}
    for name in [*clean_outputs, "comparison"]:
        width = 960 * (1 + len(clean_outputs)) if name == "comparison" else 960
        writer = imageio_ffmpeg.write_frames(str(directory / f"_{name}.mp4"), (width, 540),
            fps=output_fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1,
            output_params=["-crf", "18"])
        writer.send(None)
        writers[name] = writer
    try:
        for index, source in enumerate(raw):
            source_array = np.asarray(source)
            outputs = {name: restore_overlay(source_array, np.asarray(images[index]), masks[int(scenes[index])])
                       for name, images in clean_outputs.items()}
            comparison = np.concatenate([source_array, *outputs.values()], axis=1)
            for _ in range(2):
                for name, image in {**outputs, "comparison": comparison}.items():
                    writers[name].send(np.ascontiguousarray(image))
    finally:
        for writer in writers.values():
            writer.close()
    for name in writers:
        command = [ffmpeg, "-y", "-v", "error", "-i", str(directory / f"_{name}.mp4"),
                   "-i", str(local_source), "-map", "0:v:0", "-map", "1:a:0?", "-t", str(len(raw) / fps),
                   "-c", "copy", "-movflags", "+faststart", str(directory / f"{name}.mp4")]
        subprocess.run(command, capture_output=True, check=True)
        (directory / f"_{name}.mp4").unlink()


def empty_stats(count):
    return {"frames": count, "pose_correct": 0, "pose_count": 0, "dino_sum": 0.0,
            "input_warp_sum": 0.0, "output_warp_sum": 0.0, "pairs": 0,
            "flow_coverage_sum": 0.0, "inference_seconds": 0.0}


def add_stats(first, second):
    return {key: first.get(key, 0) + value for key, value in second.items()}


class DenseScorer:
    def __init__(self, device, references, scratch):
        from cleanfid import fid
        self.device = device
        self.models = EvaluationModels(device)
        self.inception = fid.build_feature_extractor("clean", device=device, use_dataparallel=False)
        reference_directory = scratch / "reference"
        reference_directory.mkdir()
        destinations = [reference_directory / f"{index:05d}.png" for index in range(len(references))]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(shutil.copyfile, references.image_path.tolist(), destinations))
        self.reference = self.features([str(path) for path in destinations])

    def features(self, paths):
        from cleanfid import fid
        return {"clip": self.models.clip_features(paths).numpy(),
                "inception": fid.get_files_features(paths, model=self.inception, device=self.device,
                    num_workers=0, batch_size=32, mode="clean", verbose=False)}

    def measure(self, clip_id, inputs, predicted, scenes):
        names = ["identity", *predicted]
        stats = {name: empty_stats(len(inputs)) for name in names}
        stats["identity"]["dino_sum"] = float(len(inputs))
        for index, source in enumerate(inputs):
            images = [source, *[values[index] for values in predicted.values()]]
            poses = self.models.pose.predict([np.ascontiguousarray(np.asarray(image)[:, :, ::-1]) for image in images],
                                              device=str(self.device), verbose=False)
            _, count = pose_counts(poses[0], poses[0])
            stats["identity"]["pose_count"] += count
            stats["identity"]["pose_correct"] += count
            for name, output, pose in zip(predicted, images[1:], poses[1:]):
                correct, total = pose_counts(poses[0], pose)
                stats[name]["pose_correct"] += correct
                stats[name]["pose_count"] += total
                stats[name]["dino_sum"] += self.models.dino_similarity(source, output)
            if index and scenes[index] == scenes[index - 1]:
                for name, outputs in predicted.items():
                    a, b = self.models.warping_errors(inputs[index - 1], source, outputs[index - 1], outputs[index],
                                                     cache_key=(clip_id, index))
                    stats[name]["input_warp_sum"] += a
                    stats[name]["output_warp_sum"] += b
                    stats[name]["pairs"] += 1
                    stats[name]["flow_coverage_sum"] += float(self.models._last_flow[2].float().mean())
                stats["identity"]["input_warp_sum"] += a
                stats["identity"]["output_warp_sum"] += a
                stats["identity"]["pairs"] += 1
                stats["identity"]["flow_coverage_sum"] += float(self.models._last_flow[2].float().mean())
        return stats

    def summarize(self, stats, features):
        frames, pairs, poses = stats["frames"], stats["pairs"], stats["pose_count"]
        # Full-set unbiased polynomial KID: no stochastic subset approximation.
        kid = lambda key: polynomial_kid(torch.from_numpy(features[key]), torch.from_numpy(self.reference[key]))
        return {"frames": frames, "kid": kid("inception"), "clip_kid": kid("clip"),
                "pose_pck_0.1": stats["pose_correct"] / poses if poses else None,
                "pose_keypoints": poses, "dino_similarity": stats["dino_sum"] / frames,
                "input_warping_error": stats["input_warp_sum"] / pairs if pairs else None,
                "output_warping_error": stats["output_warp_sum"] / pairs if pairs else None,
                "temporal_pairs": pairs, "mean_flow_valid_fraction": stats["flow_coverage_sum"] / pairs if pairs else None,
                "model_seconds_per_frame": stats["inference_seconds"] / frames}


def publish(directory, destination):
    frames = [path for path in directory.rglob("*.png") if path.parent.name in {"frames", "input_frames", "source_frames"}]
    # PNG is already compressed. Store it byte-for-byte and replace thousands of remote puts.
    with zipfile.ZipFile(directory / "frames.zip", "w", compression=zipfile.ZIP_STORED) as archive:
        for path in frames:
            archive.write(path, path.relative_to(directory).as_posix())
    frame_paths = set(frames)
    files = [path for path in directory.rglob("*") if path.is_file() and path.name != "_source.mp4" and path not in frame_paths]
    destination.mkdir(parents=True, exist_ok=True)
    for folder in {destination / path.relative_to(directory).parent for path in files}:
        folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(shutil.copyfile, path, destination / path.relative_to(directory)) for path in files]
        for future in futures:
            future.result()


def run_action_evaluation(data, device, track, options, hf_token=False):
    source = load_action_manifest(data.environment, options.get("input_manifest"))
    seed, fps = int(options.get("seed", 3407)), int(options.get("temporal_fps", 12))
    config = {"seed": seed, "temporal_fps": fps, "track": track,
              "dataset_fingerprint": config_hash(source[["clip_id", "sha256", "source_start_s", "source_end_s", "score_in_aggregate"]].to_dict("records")),
              "checkpoint": str(data.artifacts / "runs/cyclegan" / CYCLE_RUN / "checkpoints/latest.pt"),
              "lora_path": str(data.artifacts / "runs/diffusion" / LORA_RUN / "checkpoints/step_003000"),
              "strength": float(options.get("strength", .5)), "lora_scale": float(options.get("lora_scale", 1)),
              "inference_steps": int(options.get("inference_steps", 30)),
              "batch_size": int(options.get("batch_size", 8 if track == "cyclegan" else 4)),
              "mixed_precision": "cuda_bf16_autocast" if track == "diffusion" and device.type == "cuda" else "float32",
              "kid_estimator": "full-set unbiased polynomial, clean-fid Inception features",
              "input_scope": "owner-selected action diagnostics; match independence not certified"}
    cache = data.artifacts / "action_shots_eval" / "part_1" / config["dataset_fingerprint"] / config_hash(config) / track
    seed_everything(seed)
    with tracked_run(data, f"action_{track}", config, f"action-shots-part1-{track}") as (mlflow, output), \
            tempfile.TemporaryDirectory(prefix=f"s2a-action-{track}-") as temporary:
        scratch = Path(temporary)
        predictor = CyclePredictor(config["checkpoint"], device) if track == "cyclegan" else DiffusionPredictor(
            config["lora_path"], device, hf_token, strength=config["strength"], steps=config["inference_steps"])
        methods = {"cyclegan": 1.0} if track == "cyclegan" else {"diffusion_base": 0.0, "diffusion_lora": config["lora_scale"]}
        # Model placement initializes CUDA; the allocator cannot be reset before that.
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        scorer = DenseScorer(device, manifest(data.prepared, "testB"), scratch)
        mlflow.log_params({key: config[key] for key in ["dataset_fingerprint", "temporal_fps", "batch_size", "mixed_precision", "kid_estimator"]})
        totals, banks, summaries = {}, {}, []
        started = time.perf_counter()
        milestones = {math.ceil(len(source) * quarter / 4) for quarter in range(1, 5)}
        for number, row in enumerate(source.to_dict("records"), 1):
            destination = cache / row["clip_id"]
            done = destination / "DONE.json"
            print(json.dumps({"event": "clip_started", "clip": row["clip_id"], "number": number, "total": len(source)}), flush=True)
            if done.is_file():
                entry = json.loads(done.read_text())
                features_file = destination / "features.npz"
                if not features_file.is_file():
                    raise ValueError(f"Completed clip cache is missing features: {destination}")
                with np.load(features_file) as saved:
                    feature_bank = {name: {key: saved[f"{name}__{key}"].copy() for key in ("clip", "inception")}
                                    for name in ["identity", *methods]}
            else:
                local = scratch / row["clip_id"]
                local.mkdir()
                local_source = local / "_source.mp4"
                shutil.copyfile(row["clip_path"], local_source)
                if hashlib.sha256(local_source.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Uploaded clip checksum differs: {row['clip_id']}")
                clip_started = time.perf_counter()
                raw, inputs, masks, frames = extract_continuous(local_source, local, row["requested_duration_s"], fps)
                scenes = frames.scene_index.tolist()
                predictions, inference_seconds = {}, {}
                for name, scale in methods.items():
                    images = []
                    inference_started = time.perf_counter()
                    for start in range(0, len(inputs), config["batch_size"]):
                        batch = inputs[start:start + config["batch_size"]]
                        images.extend(predictor.predict_batch(batch, [seed] * len(batch), scale=scale,
                                      mixed_precision=track == "diffusion"))
                    inference_seconds[name] = time.perf_counter() - inference_started
                    predictions[name] = images
                    (local / name / "frames").mkdir(parents=True)
                    for index, image in enumerate(images):
                        image.save(local / name / "frames" / f"{index:05d}.png")
                    print(json.dumps({"event": "clip_inference", "clip": row["clip_id"], "method": name,
                                      "frames": len(images), "seconds": inference_seconds[name]}), flush=True)
                stats = scorer.measure(row["clip_id"], inputs, predictions, scenes)
                feature_bank = {"identity": scorer.features(frames.image_path.tolist())}
                output_frames = {}
                for name in methods:
                    stats[name]["inference_seconds"] = inference_seconds[name]
                    paths = [str(local / name / "frames" / f"{i:05d}.png") for i in range(len(inputs))]
                    feature_bank[name] = scorer.features(paths)
                    output_frames[name] = frames.assign(input_path=frames.image_path, image_path=paths)
                metrics = {name: scorer.summarize(stats[name], features) for name, features in feature_bank.items()}
                selected = np.unique(np.linspace(0, len(inputs) - 1, min(8, len(inputs))).astype(int))
                paired_grid(frames.iloc[selected].reset_index(drop=True),
                    {name: frame.iloc[selected].reset_index(drop=True) for name, frame in output_frames.items()},
                    local / "comparison.png", limit=8)
                render_outputs(local_source, local, raw, predictions, masks, scenes, fps)
                published = frames.copy()
                archive_path = str(destination / "frames.zip")
                published["frames_archive"] = archive_path
                published["input_path"] = [archive_path + f"::input_frames/{i:05d}.png" for i in range(len(inputs))]
                published["image_path"] = published.input_path
                published["original_path"] = [archive_path + f"::source_frames/{i:05d}.png" for i in range(len(inputs))]
                published["source_url"] = row["source_url"]
                published["source_timestamp_s"] = published.timestamp_s + row["source_start_s"]
                published.to_csv(local / "inputs.csv", index=False)
                for name in methods:
                    published.assign(image_path=[archive_path + f"::{name}/frames/{i:05d}.png" for i in range(len(inputs))]).to_csv(
                        local / name / "outputs.csv", index=False)
                np.savez_compressed(local / "features.npz", **{f"{name}__{key}": value for name, features in feature_bank.items() for key, value in features.items()})
                atomic_json(local / "metrics.json", metrics)
                publish(local, destination)
                entry = {"clip_id": row["clip_id"], "directory": str(destination), "score_in_aggregate": row["score_in_aggregate"],
                         "frames": len(inputs), "stats": stats, "metrics": metrics,
                         "frame_storage": "lossless PNG in frames.zip; archive::member paths",
                         "scenes": len(set(scenes)), "excluded_cut_pairs": len(inputs) - 1 - stats["identity"]["pairs"],
                         "seconds": time.perf_counter() - clip_started, "source_url": row["source_url"],
                         "source_start_s": row["source_start_s"], "source_end_s": row["source_end_s"]}
                atomic_json(done, entry)
            summaries.append(entry)
            if row["score_in_aggregate"]:
                for name, stats in entry["stats"].items():
                    totals[name] = add_stats(totals.get(name, {}), stats)
                    banks.setdefault(name, {"clip": [], "inception": []})
                    for key in banks[name]:
                        banks[name][key].append(feature_bank[name][key])
            mlflow.log_metrics({"clips_complete": number, "frames_processed": sum(e["frames"] for e in summaries)}, step=number)
            atomic_json(output / "progress.json", {"clips_complete": number, "total": len(source), "latest": entry})
            if number in milestones:
                elapsed = time.perf_counter() - started
                print(json.dumps({"event": "quartile", "clips": number, "total": len(source), "elapsed_seconds": elapsed,
                                  "eta_seconds": elapsed / number * (len(source) - number)}), flush=True)
            if not done.is_file():
                raise RuntimeError("Clip completion was not committed")
            if (scratch / row["clip_id"]).is_dir():
                shutil.rmtree(scratch / row["clip_id"])
        overall = {name: scorer.summarize(totals[name], {key: np.concatenate(values) for key, values in features.items()})
                   for name, features in banks.items()}
        for name, metrics in overall.items():
            mlflow.log_metrics({f"{name}_{key}": value for key, value in metrics.items() if isinstance(value, (int, float))})
        result = {"status": "complete", "track": track, "run_id": mlflow.active_run().info.run_id,
                  "config": config, "overall": overall, "clips": summaries, "cache": str(cache),
                  "requested_clips": len(source), "aggregate_clips": int(source.score_in_aggregate.sum()),
                  "requested_frames": sum(entry["frames"] for entry in summaries),
                  "elapsed_seconds": time.perf_counter() - started}
        if device.type == "cuda":
            result["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
            mlflow.log_metric("peak_gpu_bytes", result["peak_gpu_bytes"])
        atomic_json(output / "result.json", result)
        mlflow.log_artifact(str(output / "result.json"))
        result["result_path"] = str(output / "result.json")
        return result
