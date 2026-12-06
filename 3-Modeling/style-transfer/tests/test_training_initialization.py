"""Training startup contracts: offline architectures, Hub weights, and shot-mix reporting."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from track_a_cyclegan.initialization import build_models, initialize_from_hub, load_networks
from track_b_diffusers.lora.train import CaptionedStills, training_manifest


class CycleGANStartup(unittest.TestCase):
    def test_bundled_architectures_run_forward_and_backward_without_network_or_git(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with patch("subprocess.run", side_effect=AssertionError("must not invoke git")), \
                    patch("urllib.request.urlopen", side_effect=AssertionError("must not download code")), \
                    redirect_stdout(io.StringIO()):
                generators, discriminators, source = build_models(torch.device("cpu"), width=8)
                image = torch.rand(1, 3, 64, 64)
                generated = generators[0](image)
                reconstructed = generators[1](generated)
                loss = (reconstructed - image).abs().mean()
                loss += discriminators[0](reconstructed).square().mean()
                loss += discriminators[1](generated).square().mean()
                loss.backward()
            self.assertEqual(generated.shape, image.shape)
            self.assertEqual(sum(type(layer).__name__ == "ResnetBlock" for layer in generators[0].modules()), 9)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(any(p.grad is not None for p in model.parameters())
                                for model in generators + discriminators))
            self.assertEqual(len(source["revision"]), 40)
        finally:
            torch.set_num_threads(previous_threads)

    def test_modified_bundled_source_is_rejected(self):
        original = Path(__file__).resolve().parents[1] / "track_a_cyclegan/vendor"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("networks.py", "LICENSE.md", "source.json"):
                shutil.copyfile(original / name, root / name)
            with (root / "networks.py").open("a") as stream:
                stream.write("\n# modified\n")
            with self.assertRaisesRegex(ValueError, "differs from its pinned source"):
                load_networks(root)

    def test_hub_weights_are_pinned_and_loaded_strictly(self):
        from safetensors.torch import save_file
        first, second = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        expected = {key: torch.ones_like(value) for key, value in first.state_dict().items()}
        source = {"g_ab": {"repo_id": "example/compatible-cycle", "filename": "g_ab.safetensors"}}
        # The test exercises local safetensor loading and strict architecture matching;
        # the external Hub transport is deliberately replaced with a small fake client.
        hub = ModuleType("huggingface_hub")
        hub.model_info = Mock(return_value=SimpleNamespace(sha="a" * 40))
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "g_ab.safetensors"
            save_file(expected, str(weights))
            hub.hf_hub_download = Mock(return_value=str(weights))
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                records = initialize_from_hub([first, second], source)
            self.assertEqual(hub.hf_hub_download.call_args.kwargs["revision"], "a" * 40)
            self.assertIs(hub.hf_hub_download.call_args.kwargs["token"], False)
            self.assertEqual(records[0]["generator"], "g_ab")
            torch.testing.assert_close(first.weight, expected["weight"])
            # A differently shaped generator is not silently partially initialized.
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                with self.assertRaises(RuntimeError):
                    initialize_from_hub([torch.nn.Linear(3, 3), second], source)

    def test_default_initialization_has_no_hub_dependency(self):
        self.assertEqual(initialize_from_hub([], {}), [])


class LoRAShotMix(unittest.TestCase):
    def write_manifest(self, root, wide, closeup):
        rows = [{"image_path": f"{label}_{index}.png", "shot_type": label,
                 "caption": "s2a_style, soccer player on a pitch", "approved": True}
                for label, count in (("wide", wide), ("closeup", closeup)) for index in range(count)]
        path = root / "images.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_zero_closeups_is_allowed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_manifest(Path(temporary), 150, 0)
            dataset = CaptionedStills(path, True, 3407, [[768, 448]])
            self.assertEqual(dataset.closeup_fraction, 0)
            self.assertEqual(len(dataset), 150)

    def test_high_closeup_share_is_allowed_in_benchmark_and_full_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_manifest(Path(temporary), 0, 200)
            for approved_only in (False, True):
                dataset = CaptionedStills(path, approved_only, 3407, [[768, 448]])
                self.assertEqual(dataset.closeup_fraction, 1.0)
                self.assertEqual(dataset.shot_counts, {"closeup": 200})

    def test_training_shot_filter_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_manifest(Path(temporary), 150, 50)
            dataset = CaptionedStills(path, True, 3407, [[768, 448]], shot_types=["wide"])
            self.assertEqual(dataset.shot_counts, {"wide": 150})
            self.assertEqual(dataset.closeup_fraction, 0)

    def test_full_training_still_requires_enough_approved_images_after_filtering(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_manifest(Path(temporary), 6, 160)
            with self.assertRaisesRegex(ValueError, "150–300"):
                CaptionedStills(path, True, 3407, [[768, 448]], shot_types=["wide"])


class LoRAReviewPolicy(unittest.TestCase):
    def test_full_training_uses_curated_manifest_by_default(self):
        path, reviewed = training_manifest(Path("prepared"), "train")
        self.assertEqual(path, Path("prepared/lora_curated.csv"))
        self.assertTrue(reviewed)

    def test_explicit_candidate_override_never_marks_images_reviewed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pd.DataFrame([{"image_path": "candidate.png", "shot_type": "closeup",
                           "caption": "s2a_style, soccer player", "approved": False}]).to_csv(
                               root / "lora_candidates.csv", index=False)
            path, reviewed = training_manifest(root, "train", allow_unreviewed_data=True)
            dataset = CaptionedStills(path, reviewed, 3407, [[768, 448]])
            self.assertEqual(path.name, "lora_candidates.csv")
            self.assertFalse(dataset.reviewed)
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.closeup_fraction, 1.0)

    def test_benchmark_remains_unreviewed_and_invalid_mode_is_rejected(self):
        path, reviewed = training_manifest(Path("prepared"), "benchmark")
        self.assertEqual(path.name, "lora_candidates.csv")
        self.assertFalse(reviewed)
        with self.assertRaisesRegex(ValueError, "mode"):
            training_manifest(Path("prepared"), "typo")


if __name__ == "__main__":
    unittest.main()
