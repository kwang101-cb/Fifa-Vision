"""Numerical regression tests for evaluation conventions used by both tracks."""

from pathlib import Path
from types import SimpleNamespace
import sys
import random
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import polynomial_kid, pose_counts, sample_by_flow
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
