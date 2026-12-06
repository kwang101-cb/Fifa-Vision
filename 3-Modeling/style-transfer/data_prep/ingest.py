"""Prepare shared frame manifests, frozen source splits, and LoRA candidates."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import tempfile
import time

import cv2
import pandas as pd
from PIL import Image
from data_prep.anime import AnimeFilter, training_source
from data_prep.balance import ShotClassifier, balance_domains
from data_prep.extraction import extract_video, publish_video
from data_prep.progress import VideoProgress, ordered_parallel
from eval.contact_sheet import contact_sheet
from s2a.runtime import ProjectData, atomic_json, config_hash, seed_everything, tracked_run


def extract_domains(data, root, config, device, held_matches, mlflow, output):
    """Overlap CPU/I/O workers with one ordered GPU consumer for OCR and CLIP."""
    cv2.setNumThreads(1)
    workers = max(1, min(int(config.get("video_workers", 8)), os.cpu_count() or 1))
    classifier, anime_filter = None, None
    results = {"real": [], "anime": []}
    real_items = [(row, "real", "eval_pool" if str(row["match_id"]) in held_matches else "train")
                  for row in data.real.to_dict("records")]
    references = data.anime.loc[data.anime.kind == "episode_full"].sort_values("clip_id")
    training = data.anime.loc[data.anime.kind.map(training_source)].sort_values("clip_id")
    anime_items = [(row, "anime", split) for frame, split in ((references, "reference"), (training, "train"))
                   for row in frame.to_dict("records")]
    scratch_parent = config.get("scratch_root") or tempfile.gettempdir()
    Path(scratch_parent).mkdir(parents=True, exist_ok=True)
    reference_count = 0
    with tempfile.TemporaryDirectory(prefix="s2a-preparation-", dir=scratch_parent) as temporary, \
            ThreadPoolExecutor(max_workers=config.get("io_workers", 8), thread_name_prefix="s2a-publish") as io_pool:
        scratch = Path(temporary)
        for domain, items in (("real", real_items), ("anime", anime_items)):
            progress = VideoProgress(domain, len(items), scratch / "logs", output / "progress", mlflow, workers)
            # The worker checks this shared flag before staging another reference episode.
            reference_quota = {"full": False}

            def work(item):
                row, item_domain, split = item
                if split == "reference" and reference_quota["full"]:
                    return {"quota_skipped": True, "row": row, "records": [], "timing": {}}
                return extract_video(item, root, scratch, config)

            try:
                for payload in ordered_parallel(work, items, workers):
                    row = payload["row"]
                    video_started = time.perf_counter()
                    if payload.get("quota_skipped"):
                        progress.record({"clip_id": row["clip_id"], "frames": 0, "quota_skipped": True})
                        continue
                    records = payload["records"]
                    if domain == "anime":
                        if anime_filter is None:
                            anime_filter = AnimeFilter(str(device))
                        if payload["split"] == "reference":
                            remaining = max(0, config["anime_reference_frames"] - reference_count)
                        else:
                            remaining = None
                        if remaining == 0:
                            records = []
                        elif payload["cached"]:
                            records = records if remaining is None else records[:remaining]
                            anime_filter.restore_hashes(records)
                        else:
                            before = time.perf_counter()
                            accepted = []
                            batch_size = config.get("ocr_batch_size", 16)
                            for start in range(0, len(records), batch_size):
                                if remaining is not None and len(accepted) >= remaining:
                                    break  # Stop OCR as soon as the accepted reference quota is met.
                                batch = records[start:start + batch_size]
                                images = [Image.open(record["_local_path"]).convert("RGB") for record in batch]
                                decisions = anime_filter.accept_batch(images, batch_size=batch_size,
                                    limit=None if remaining is None else remaining - len(accepted))
                                for record, (keep, digest) in zip(batch, decisions):
                                    if keep and (remaining is None or len(accepted) < remaining):
                                        accepted.append({**record, "perceptual_hash": digest})
                                for image in images:
                                    image.close()
                            records = accepted
                            payload["timing"]["filter_seconds"] = time.perf_counter() - before
                        if payload["split"] == "reference":
                            reference_count += len(records)
                            reference_quota["full"] = reference_count >= config["anime_reference_frames"]
                    if records and not payload["cached"]:
                        before = time.perf_counter()
                        if classifier is None:
                            classifier = ShotClassifier(device)
                        labels = classifier.label([record["_local_path"] for record in records], config["clip_batch_size"])
                        for record, (label, score) in zip(records, labels):
                            record["shot_type"], record["shot_score"] = label, score
                        payload["timing"]["classify_seconds"] = time.perf_counter() - before
                    # Do not overwrite a previously populated reference cache with a quota skip.
                    if domain == "anime" and payload["split"] == "reference" and not records and remaining == 0:
                        if payload["local_root"]:
                            import shutil
                            shutil.rmtree(payload["local_root"])
                        progress.record({"clip_id": row["clip_id"], "frames": 0, "quota_skipped": True,
                                         **payload["timing"]})
                        continue
                    records = publish_video(payload, records, io_pool)
                    results[domain].extend(records)
                    progress.record({"clip_id": row["clip_id"], "split": payload["split"], "frames": len(records),
                                     "cached": payload["cached"], "legacy_reused": payload["legacy_reused"],
                                     **payload["timing"], "consumer_seconds": time.perf_counter() - video_started})
            finally:
                progress.persist()
            mlflow.log_artifact(str(output / "progress" / f"{domain}_quartiles.json"), "progress")
    return results["real"], results["anime"]


def prepare_data(data: ProjectData, config: dict, device) -> dict:
    preparation_started = time.perf_counter()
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
        real_records, anime_records = extract_domains(data, root, config, device, held_matches, mlflow, output)
        if not real_records or not anime_records:
            raise ValueError("Frame preparation produced an empty domain. Inspect source filters.")
        real, anime = pd.DataFrame(real_records), pd.DataFrame(anime_records)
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
                  "anime_reference_actual": len(test_b), "prepared": str(root),
                  "progress_directory": str(output / "progress"),
                  "preparation_seconds": time.perf_counter() - preparation_started}
        mlflow.log_metric("preparation_seconds", result["preparation_seconds"])
        mlflow.set_tag("preparation_stage", "ready")
        atomic_json(ready, result)
        mlflow.log_artifact(str(ready))
        mlflow.log_artifact(str(root / "splits.json"))
        return result


def classifier_description(label: str) -> str:
    return {"wide": "soccer pitch, soccer players, wide stadium view",
            "medium": "soccer players running on the pitch, medium view",
            "closeup": "soccer player, close-up view",
            "crowd": "spectators in a soccer stadium"}[label]
