"""Regression tests for parallel extraction, bounded work, reuse, and quartile logs."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prep.hashes import HashIndex
from data_prep.progress import VideoProgress, ordered_parallel


class PreparationContracts(unittest.TestCase):
    def test_hash_index_matches_brute_force_at_distance_boundary(self):
        randomizer = random.Random(41)
        values = [randomizer.getrandbits(64) for _ in range(250)]
        index = HashIndex(4)
        for value in values:
            index.add(value)
        queries = [randomizer.getrandbits(64) for _ in range(100)]
        queries += [value ^ ((1 << bits) - 1) for value in values[:10] for bits in (0, 4, 5)]
        for query in queries:
            self.assertEqual(index.contains(query), any((query ^ value).bit_count() <= 4 for value in values))

    def test_quartile_events_round_up_video_counts_and_persist_details(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            mlflow = Mock()
            progress = VideoProgress("real", 9, root / "scratch", root / "durable", mlflow, 4)
            for index in range(9):
                progress.record({"clip_id": str(index), "frames": 2, "decode_seconds": index + 1})
            events = json.loads((root / "durable/real_quartiles.json").read_text())
            self.assertEqual([event["quartile_percent"] for event in events], [25, 50, 75, 100])
            self.assertEqual([event["videos_completed"] for event in events], [3, 5, 7, 9])
            self.assertEqual(events[-1]["video_timing_seconds"]["decode_seconds"]["p50"], 5)
            self.assertEqual(len((root / "durable/real_videos.jsonl").read_text().splitlines()), 9)
            self.assertEqual(mlflow.log_metrics.call_count, 4)

    def test_parallel_work_is_bounded_and_results_stay_in_source_order(self):
        import threading
        release = threading.Event()
        submitted = []
        def work(index):
            submitted.append(index)
            if index == 0:
                release.wait(2)
            return index
        iterator = ordered_parallel(work, range(15), 3)
        timer = threading.Timer(.1, release.set)
        timer.start()
        self.assertEqual(next(iterator), 0)
        self.assertLessEqual(len(submitted), 3)
        self.assertEqual(list(iterator), list(range(1, 15)))
        timer.join()

    def test_extraction_enforces_limits_and_reuses_committed_source(self):
        from concurrent.futures import ThreadPoolExecutor
        from data_prep.extraction import extract_video, publish_video
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            self.assertTrue(writer.isOpened())
            for index in range(60):
                writer.write(np.full((48, 64, 3), index * 3, dtype=np.uint8))
            writer.release()
            scratch, prepared = root / "scratch", root / "prepared"
            scratch.mkdir()
            row = {"clip_path": str(source), "clip_id": "test", "shot_t_in_clip_s": 5, "match_id": 1}
            config = {"still_fps": 1, "real_end_seconds": 8, "minimum_scene_seconds": 1,
                      "scene_frame_skip": 0, "scene_downscale": 1}
            payload = extract_video((row, "real", "train"), prepared, scratch, config)
            self.assertFalse(payload["cached"])
            self.assertTrue(payload["records"])
            self.assertTrue(all(record["timestamp_s"] < 3 for record in payload["records"]))
            for record in payload["records"]:
                record["shot_type"], record["shot_score"] = "wide", 1.0
            with ThreadPoolExecutor(2) as pool:
                records = publish_video(payload, payload["records"], pool)
            with patch("data_prep.extraction.scene_ranges", side_effect=AssertionError("must not decode again")):
                repeated = extract_video((row, "real", "train"), prepared, scratch, config)
            self.assertTrue(repeated["cached"])
            self.assertEqual(repeated["records"], records)
            # Adopt completed output from the old pilot even without a source marker.
            payload["marker"].unlink()
            with patch("data_prep.extraction.scene_ranges", side_effect=AssertionError("must reuse legacy frames")):
                legacy = extract_video((row, "real", "train"), prepared, scratch, config)
            self.assertTrue(legacy["legacy_reused"])
            with ThreadPoolExecutor(2) as pool:
                publish_video(legacy, legacy["records"], pool)
            # An incomplete publish is never considered reusable.
            Path(records[0]["image_path"]).unlink()
            with patch("data_prep.extraction.scene_ranges", side_effect=RuntimeError("cache invalidated")):
                with self.assertRaisesRegex(RuntimeError, "cache invalidated"):
                    extract_video((row, "real", "train"), prepared, scratch, config)

    def test_anime_decode_cap_applies_before_filtering(self):
        from data_prep.extraction import extract_video
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "anime.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            for index in range(60):
                writer.write(np.full((48, 64, 3), index * 3, dtype=np.uint8))
            writer.release()
            scratch = root / "scratch"
            scratch.mkdir()
            row = {"clip_path": str(source), "clip_id": "anime"}
            config = {"still_fps": 1, "minimum_scene_seconds": 1, "scene_frame_skip": 0,
                      "scene_downscale": 1, "anime_max_frames_per_video": 2, "anime_max_seconds": 180}
            payload = extract_video((row, "anime", "train"), root / "prepared", scratch, config)
            self.assertLessEqual(len(payload["records"]), 2)
            self.assertTrue(all(record["timestamp_s"] < 2 for record in payload["records"]))


if __name__ == "__main__":
    unittest.main()
