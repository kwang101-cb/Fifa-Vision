"""Inference preserves input provenance, geometry, noise pairing, and video timing."""

from pathlib import Path
import sys
import subprocess
from contextlib import contextmanager
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2a.predict import (DiffusionPredictor, input_frames, letterbox, predict_frames,
                         predict_video, video_sample_indices, run_testing)


class InferenceContracts(unittest.TestCase):
    def test_cold_cuda_start_initializes_model_before_reading_allocator_stats(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.png"
            Image.new("RGB", (48, 32), "blue").save(source)
            output = root / "run"
            output.mkdir()
            initialized = False
            logger = Mock()
            logger.active_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="test"))

            @contextmanager
            def tracked(*args):
                yield logger, output

            def build(*args):
                nonlocal initialized
                initialized = True
                predictor = Mock(side_effect=lambda image, **kwargs: image.copy())
                predictor.step = 21345
                return predictor

            def reset(*args):
                if not initialized:
                    raise RuntimeError("Invalid device argument")

            with patch("s2a.predict.tracked_run", tracked), patch("s2a.predict.CyclePredictor", side_effect=build), \
                    patch("torch.cuda.reset_peak_memory_stats", side_effect=reset), \
                    patch("torch.cuda.max_memory_allocated", return_value=123):
                result = run_testing(SimpleNamespace(artifacts=root, prepared=root), torch.device("cuda:0"),
                                     "cyclegan", {"input_path": str(source), "evaluate": "false"})
            self.assertEqual(result["peak_gpu_bytes"], 123)
            self.assertTrue((output / "comparison.png").exists())

    def test_letterbox_preserves_portrait_aspect_and_crop(self):
        original = Image.new("RGB", (100, 200), "red")
        padded, box = letterbox(original, (768, 448))
        self.assertEqual(padded.size, (768, 448))
        self.assertEqual((box[2] - box[0], box[3] - box[1]), (224, 448))
        self.assertEqual(padded.crop(box).getpixel((100, 100)), (255, 0, 0))

    def test_frozen_input_selection_matches_baseline_and_keeps_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = pd.DataFrame([{"clip_id": clip, "image_path": f"{clip}_{n}.png"}
                                 for clip in ("a", "b") for n in range(6)])
            rows.to_csv(root / "testA.csv", index=False)
            selected = input_frames(SimpleNamespace(prepared=root))
            self.assertEqual(selected.image_path.tolist(), rows.groupby("clip_id").head(4).image_path.tolist())

    def test_prediction_manifests_keep_sources_and_identical_noise_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.png"
            Image.new("RGB", (48, 32), "blue").save(source)
            frames = pd.DataFrame([{"image_path": str(source), "clip_id": "test", "timestamp_s": 2}])
            predictor = Mock(side_effect=lambda image, **kwargs: image.copy())
            first = predict_frames(predictor, frames, root / "base", 3407, 0)
            second = predict_frames(predictor, frames, root / "lora", 3407, 1)
            self.assertEqual(first.iloc[0].input_path, str(source))
            self.assertEqual(second.iloc[0].timestamp_s, 2)
            self.assertEqual([call.kwargs["seed"] for call in predictor.call_args_list], [3407, 3407])
            self.assertNotEqual(first.iloc[0].image_path, second.iloc[0].image_path)

    def test_base_comparison_disables_adapter_without_changing_prompt_or_seed(self):
        predictor = DiffusionPredictor.__new__(DiffusionPredictor)
        predictor.device = torch.device("cpu")
        predictor.strength, predictor.steps, predictor.guidance = .5, 30, 7.5
        predictor.prompt, predictor.negative = "same prompt", "negative"
        predictor.pipe = Mock(return_value=SimpleNamespace(images=[Image.new("RGB", (768, 448))]))
        image = Image.new("RGB", (960, 540))
        predictor(image, seed=3407, scale=0)
        predictor.pipe.disable_lora.assert_called_once()
        predictor(image, seed=3407, scale=.5)
        predictor.pipe.enable_lora.assert_called_once()
        predictor.pipe.set_adapters.assert_called_once_with("s2a", adapter_weights=.5)
        calls = predictor.pipe.call_args_list
        self.assertEqual([call.kwargs["prompt"] for call in calls], ["same prompt"] * 2)
        self.assertEqual([call.kwargs["generator"].initial_seed() for call in calls], [3407] * 2)

    def test_sampling_respects_video_time_and_invalid_arguments(self):
        indices = video_sample_indices(30, 2, 3, 12)
        self.assertEqual(len(indices), 36)
        self.assertEqual(indices[0], 60)
        self.assertEqual(indices[-1], 148)
        for arguments in ((0, 0, 3, 12), (30, -1, 3, 12), (30, 0, 0, 12)):
            with self.assertRaises(ValueError):
                video_sample_indices(*arguments)

    def test_video_baseline_encodes_twos_and_side_by_side_without_audio(self):
        import imageio_ffmpeg
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.mp4"
            writer = imageio_ffmpeg.write_frames(str(source), (96, 64), fps=12, codec="libx264")
            writer.send(None)
            for index in range(24):
                writer.send(np.full((64, 96, 3), index * 8, dtype=np.uint8))
            writer.close()
            predictor = lambda image, **kwargs: image.copy()
            result = predict_video(predictor, source, root / "output", start_s=.25, duration_s=1.5)
            self.assertEqual(result["unique_frames"], 18)
            self.assertEqual(result["encoded_fps"], 24)
            capture = cv2.VideoCapture(result["comparison"])
            try:
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 36)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_WIDTH), 1920)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_HEIGHT), 540)
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 24)
            finally:
                capture.release()

    def test_video_retains_an_existing_audio_stream(self):
        import imageio_ffmpeg
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            source = root / "with_audio.mp4"
            subprocess.run([ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=green:s=96x64:r=12:d=1",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264",
                            "-c:a", "aac", "-shortest", str(source)], capture_output=True, check=True)
            result = predict_video(lambda image, **kwargs: image.copy(), source, root / "output", duration_s=1)
            decoded = subprocess.run([ffmpeg, "-i", result["comparison"], "-map", "0:a:0",
                                      "-frames:a", "1", "-f", "null", "-"], capture_output=True)
            self.assertEqual(decoded.returncode, 0, decoded.stderr.decode()[-1000:])


if __name__ == "__main__":
    unittest.main()
