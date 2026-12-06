"""Bounded parallel work and durable video progress at each quartile."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np


def ordered_parallel(function, items, workers):
    """Keep at most `workers` videos on scratch; yield in deterministic source order."""
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="s2a-video") as pool:
        pending = deque()
        for _ in range(workers):
            item = next(iterator, None)
            if item is not None:
                pending.append(pool.submit(function, item))
        try:
            while pending:
                yield pending.popleft().result()
                item = next(iterator, None)
                if item is not None:
                    pending.append(pool.submit(function, item))
        finally:
            for future in pending:
                future.cancel()


class VideoProgress:
    def __init__(self, stage, total, local_root, destination, mlflow, workers=1):
        self.stage, self.total = stage, total
        self.destination, self.mlflow = Path(destination), mlflow
        self.path = Path(local_root) / f"{stage}_videos.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows, self.events = [], []
        self.next_quartile = 1
        self.started = time.perf_counter()
        print(json.dumps({"event": "stage_started", "stage": stage,
                          "videos_total": total, "workers": workers}), flush=True)

    def record(self, row):
        self.rows.append(row)
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, default=str) + "\n")
        while self.next_quartile <= 4 and len(self.rows) >= math.ceil(self.total * self.next_quartile / 4):
            self.emit(25 * self.next_quartile)
            self.next_quartile += 1

    def emit(self, percent):
        elapsed = time.perf_counter() - self.started
        count = len(self.rows)
        timings = {}
        for key in sorted({key for row in self.rows for key in row if key.endswith("_seconds")}):
            values = [row[key] for row in self.rows if key in row and not row.get("quota_skipped")]
            if values:
                timings[key] = {f"p{p}": float(np.percentile(values, p)) for p in (25, 50, 75, 95)}
                timings[key]["sum"] = float(sum(values))
        event = {"event": "video_quartile", "stage": self.stage, "quartile_percent": percent,
                 "videos_completed": count, "videos_total": self.total,
                 "cached_videos": sum(bool(row.get("cached")) for row in self.rows),
                 "legacy_reused_videos": sum(bool(row.get("legacy_reused")) for row in self.rows),
                 "quota_skipped_videos": sum(bool(row.get("quota_skipped")) for row in self.rows),
                 "frames": sum(row.get("frames", 0) for row in self.rows),
                 "elapsed_seconds": elapsed, "videos_per_second": count / max(elapsed, 1e-6),
                 "eta_seconds": elapsed * (self.total - count) / max(count, 1),
                 "video_timing_seconds": timings}
        self.events.append(event)
        print(json.dumps(event), flush=True)
        self.persist()
        metrics = {key: value for key, value in event.items() if isinstance(value, (int, float))}
        for timing, quantiles in timings.items():
            metrics.update({f"{timing}_{key}": value for key, value in quantiles.items()})
        self.mlflow.log_metrics({f"{self.stage}_{key}": value for key, value in metrics.items()}, step=count)
        self.mlflow.set_tag("preparation_stage", f"{self.stage}:{percent}%")
        self.mlflow.log_artifact(str(self.path), "progress")

    def persist(self):
        self.destination.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            temporary = self.destination / (self.path.name + ".tmp")
            shutil.copyfile(self.path, temporary)
            temporary.replace(self.destination / self.path.name)
        target = self.destination / f"{self.stage}_quartiles.json"
        target.write_text(json.dumps(self.events, indent=2) + "\n")
