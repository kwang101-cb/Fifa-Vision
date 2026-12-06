"""Manual window parsing, dense scene boundaries, batching, and flow reuse."""

import importlib.util
from pathlib import Path
import sys
import io
import zipfile
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.action_shots import add_stats, empty_stats, scene_labels, publish, load_action_manifest
from eval.metrics import EvaluationModels, read_rgb
from s2a.predict import CyclePredictor, DiffusionPredictor
from sync_action_shots import read_windows


class ActionShots(unittest.TestCase):
    def test_local_and_volume_loaders_keep_identity_and_use_their_own_media(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.csv"
            pd.DataFrame([{"clip_id": "clip", "filename": "clip.mp4", "local_path": "/old/host/clip.mp4",
                           "volume_path": "/Volumes/catalog/schema/volume/clip.mp4", "sha256": "same-hash",
                           "uploaded_verified": True, "score_in_aggregate": True}]).to_csv(path, index=False)
            local = load_action_manifest("local", path)
            remote = load_action_manifest("databricks", path)
            self.assertEqual(local.clip_path.iloc[0], str(path.parent / "clip.mp4"))
            self.assertEqual(remote.clip_path.iloc[0], "/Volumes/catalog/schema/volume/clip.mp4")
            self.assertEqual(local.drop(columns="clip_path").to_dict("records"), remote.drop(columns="clip_path").to_dict("records"))

    def test_lossless_bulk_publish_retains_all_frames_and_uses_readable_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "scratch", root / "volume"
            for folder in ["source_frames", "input_frames", "model/frames"]:
                (source / folder).mkdir(parents=True)
                Image.new("RGB", (48, 32), "red").save(source / folder / "00000.png")
            (source / "_source.mp4").write_bytes(b"original-source-is-not-published")
            (source / "comparison.mp4").write_bytes(b"video")
            publish(source, target)
            self.assertFalse((target / "_source.mp4").exists())
            self.assertFalse((target / "input_frames/00000.png").exists())
            with zipfile.ZipFile(target / "frames.zip") as archive:
                self.assertEqual(len(archive.namelist()), 3)
                self.assertEqual(archive.read("input_frames/00000.png"), (source / "input_frames/00000.png").read_bytes())
            image = read_rgb(str(target / "frames.zip") + "::model/frames/00000.png")
            self.assertEqual(image.getpixel((20, 20)), (255, 0, 0))
            self.assertEqual((target / "comparison.mp4").read_bytes(), b"video")

    def test_manual_part1_and_overlap_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manual.md"
            path.write_text("Part 1\nhttps://www.youtube.com/watch?v=QtSMXXJq11Q\n00:37-00:40\n00:37-00:41\nPart 2\nhttps://www.youtube.com/watch?v=YcbRwXDbAJg\n00:11-00:14\n")
            rows = read_windows(path)
            self.assertEqual(len(rows), 2)
            self.assertFalse(rows[0]["score_in_aggregate"])
            self.assertTrue(rows[1]["score_in_aggregate"])
            self.assertEqual(rows[0]["overlap_with"], rows[1]["clip_id"])

    def test_invalid_window_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manual.md"
            path.write_text("Part 1\nhttps://www.youtube.com/watch?v=QtSMXXJq11Q\n00:14-00:07\n")
            with self.assertRaises(ValueError):
                read_windows(path)

    def test_scene_boundary_does_not_label_one_sequence_as_continuous(self):
        images = [Image.new("RGB", (160, 90), color) for color in ["black"] * 6 + ["white"] * 6]
        labels = scene_labels(images, 12)
        self.assertEqual(len(set(labels[:6])), 1)
        self.assertNotEqual(labels[5], labels[6])

    def test_cycle_batch_preserves_each_input_and_geometry(self):
        predictor = CyclePredictor.__new__(CyclePredictor)
        predictor.device = torch.device("cpu")
        predictor.model = lambda batch: batch
        originals = [Image.new("RGB", (96, 54), "red"), Image.new("RGB", (54, 96), "blue")]
        outputs = predictor.predict_batch(originals, [3407, 3407])
        self.assertEqual([image.size for image in outputs], [image.size for image in originals])
        self.assertEqual(outputs[0].getpixel((40, 20)), (255, 0, 0))
        self.assertEqual(outputs[1].getpixel((20, 40)), (0, 0, 255))

    def test_diffusion_batch_resets_noise_for_matched_frame_comparisons(self):
        predictor = DiffusionPredictor.__new__(DiffusionPredictor)
        predictor.device = torch.device("cpu")
        predictor.strength, predictor.steps, predictor.guidance = .5, 30, 7.5
        predictor.prompt, predictor.negative = "prompt", "negative"
        from types import SimpleNamespace
        predictor.pipe = Mock(return_value=SimpleNamespace(images=[Image.new("RGB", (768, 448))] * 2))
        images = [Image.new("RGB", (960, 540))] * 2
        outputs = predictor.predict_batch(images, [3407, 3407], scale=0)
        generators = predictor.pipe.call_args.kwargs["generator"]
        self.assertEqual([generator.initial_seed() for generator in generators], [3407, 3407])
        self.assertIsNot(generators[0], generators[1])
        self.assertEqual(len(outputs), 2)
        predictor.pipe.disable_lora.assert_called_once()

    def test_flow_reuse_keeps_new_output_errors_and_invalidates_new_pairs(self):
        model = EvaluationModels.__new__(EvaluationModels)
        model.device = torch.device("cpu")
        model.flow_transform = lambda a, b: (a, b)
        model.raft = Mock(return_value=[torch.zeros(1, 2, 544, 960)])
        source = Image.new("RGB", (960, 540), "white")
        dark = Image.new("RGB", (960, 540), "black")
        first = model.warping_errors(source, source, source, source, cache_key=("clip", 1))
        second = model.warping_errors(source, source, source, dark, cache_key=("clip", 1))
        self.assertEqual(model.raft.call_count, 2)
        self.assertAlmostEqual(first[1], 0)
        self.assertAlmostEqual(second[1], 1)
        model.warping_errors(source, source, source, source, cache_key=("clip", 2))
        self.assertEqual(model.raft.call_count, 4)

    def test_stats_are_weighted_by_frames_keypoints_and_temporal_pairs(self):
        first, second = empty_stats(2), empty_stats(5)
        first.update({"pairs": 1, "pose_correct": 3, "pose_count": 4})
        second.update({"pairs": 3, "pose_correct": 1, "pose_count": 2})
        combined = add_stats(first, second)
        self.assertEqual((combined["frames"], combined["pairs"]), (7, 4))
        self.assertEqual(combined["pose_correct"] / combined["pose_count"], 4 / 6)


if __name__ == "__main__":
    unittest.main()
