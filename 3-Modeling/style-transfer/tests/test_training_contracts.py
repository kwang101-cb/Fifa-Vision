"""Numerical regression tests for evaluation conventions used by both tracks."""

from pathlib import Path
from types import SimpleNamespace
import sys
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import evaluate_frames, polynomial_kid, pose_counts, sample_by_flow
from s2a.runtime import capture_rng_state, load_data, restore_rng_state, seed_everything


class EvaluationContracts(unittest.TestCase):
    def test_zero_flow_preserves_image(self):
        image = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(1, 3, 8, 8)
        warped = sample_by_flow(image, torch.zeros(1, 2, 8, 8))
        torch.testing.assert_close(warped, image, atol=2e-5, rtol=0)

    def test_backward_flow_samples_previous_frame(self):
        image = torch.arange(8, dtype=torch.float32)[None, None, None].expand(1, 1, 8, 8)
        flow = torch.zeros(1, 2, 8, 8)
        flow[:, 0] = -1
        warped = sample_by_flow(image, flow)
        torch.testing.assert_close(warped[..., 1:], image[..., :-1], atol=1e-5, rtol=0)

    def test_missing_output_person_is_counted_as_pose_failure(self):
        source = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=torch.tensor([[0., 0., 100., 100.]])),
            keypoints=SimpleNamespace(xy=torch.ones(1, 17, 2), conf=torch.ones(1, 17)),
        )
        output = SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.empty(0, 4)), keypoints=None)
        self.assertEqual(pose_counts(source, output), (0, 17))

    def test_kid_is_undefined_with_one_reference(self):
        self.assertIsNone(polynomial_kid(torch.ones(2, 4), torch.ones(1, 4)))

    def test_evaluation_uses_real_cleanfid_api_with_small_reference_sets(self):
        # Keep compute_kid and its kernel calculation real. Stub only expensive model
        # construction and feature extraction, so unsupported API arguments still fail.
        from cleanfid import fid
        output_features = np.array([[.1, .2, .3, .4], [.4, .3, .2, .1]], dtype=np.float32)
        reference_features = np.array([[.2, .3, .4, .5], [.5, .4, .3, .2], [.1, .3, .2, .4]], dtype=np.float32)
        def features(directory, *args, **kwargs):
            return output_features if Path(directory).name == "outputs" else reference_features
        outputs = pd.DataFrame([
            {"image_path": f"out_{index}.png", "input_path": f"in_{index}.png", "clip_id": "clip",
             "scene_index": 0, "timestamp_s": index, "shot_type": "wide"}
            for index in range(2)
        ])
        reference = pd.DataFrame({"image_path": ["ref_0.png", "ref_1.png", "ref_2.png"],
                                  "shot_type": ["wide"] * 3})
        no_pose = SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.empty(0, 4)), keypoints=None)
        models = Mock()
        models.image.side_effect = lambda path: Image.new("RGB", (32, 18))
        models.clip_features.side_effect = [torch.from_numpy(output_features), torch.from_numpy(reference_features)]
        models.dino_similarity.return_value = 1.0
        models.pose.predict.return_value = [no_pose, no_pose]
        models.warping_errors.return_value = (.2, .2)
        with tempfile.TemporaryDirectory(prefix="s2a-kid-api-") as temporary, \
                patch.object(fid, "build_feature_extractor", return_value=object()) as build, \
                patch.object(fid, "get_folder_features", side_effect=features):
            result = evaluate_frames(outputs, reference, torch.device("cpu"), Path(temporary) / "metrics.json",
                                     models=models)
        self.assertTrue(np.isfinite(result["overall"]["kid"]))
        self.assertTrue(np.isfinite(result["wide"]["kid"]))
        self.assertEqual(build.call_count, 2)
        # The same temporal pair is reused across overall/category summaries.
        models.warping_errors.assert_called_once()

    def test_resume_restores_all_random_generators(self):
        seed_everything(3407)
        state = capture_rng_state()
        expected = (random.random(), float(np.random.random()), torch.rand(4))
        restore_rng_state(state)
        actual = (random.random(), float(np.random.random()), torch.rand(4))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2])

    def test_loader_filters_shootouts_and_resolves_scoped_paths(self):
        with tempfile.TemporaryDirectory(prefix="s2a-contract-") as temporary:
            raw = Path(temporary)
            (raw / "preliminary_training").mkdir()
            (raw / "anime").mkdir()
            pd.DataFrame([
                {"clip_id": "shot", "clip_file": "clips/shot.mp4", "is_shootout": False},
                {"clip_id": "shootout", "clip_file": "clips/shootout.mp4", "is_shootout": True},
            ]).to_csv(raw / "preliminary_training/labels.csv", index=False)
            (raw / "anime/example__clip__12345678901.mp4").touch()
            data = load_data("local", local_raw_root=raw, artifact_root=raw / "outputs")
            self.assertEqual(data.real.clip_id.tolist(), ["shot"])
            self.assertEqual(data.real.clip_path.tolist(), [str(raw / "preliminary_training/clips/shot.mp4")])
            self.assertEqual(data.anime.source_group.tolist(), ["example/12345678901"])


if __name__ == "__main__":
    unittest.main()
