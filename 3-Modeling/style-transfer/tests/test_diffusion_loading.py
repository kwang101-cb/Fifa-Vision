"""Regressions for single-file checkpoints, config revisions, and inference reuse."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from track_b_diffusers.base_model import CONFIG_FILES, REQUIRED_CONFIG_FILES, load_base_pipeline, resolve_base_model


class DiffusionLoading(unittest.TestCase):
    def setUp(self):
        self.config = {"base_model": "example/anime", "base_model_revision": "a" * 40,
                       "base_model_format": "single_file", "base_model_filename": "anime.safetensors",
                       "base_model_config_repo": "example/sd15-config", "base_model_config_revision": "b" * 40}
        self.source = {"repo_id": "example/anime", "revision": "a" * 40, "format": "single_file",
                       "filename": "anime.safetensors", "config_repo_id": "example/sd15-config",
                       "config_revision": "b" * 40, "license": "test"}
        self.hub = ModuleType("huggingface_hub")

    def test_checkpoint_without_model_index_resolves_as_single_file(self):
        checkpoint = SimpleNamespace(sha="a" * 40, card_data={"license": "test"},
                                     siblings=[SimpleNamespace(rfilename="anime.safetensors")])
        configs = SimpleNamespace(sha="b" * 40,
                                  siblings=[SimpleNamespace(rfilename=name) for name in REQUIRED_CONFIG_FILES])
        self.hub.model_info = Mock(side_effect=[checkpoint, configs])
        with patch.dict(sys.modules, {"huggingface_hub": self.hub}):
            source = resolve_base_model({**self.config, "base_model_format": "auto"})
        self.assertEqual(source, self.source)
        self.assertEqual(self.hub.model_info.call_args_list[1].kwargs["revision"], "b" * 40)

    def test_directory_loader_is_rejected_for_checkpoint_only_repository(self):
        self.hub.model_info = Mock(return_value=SimpleNamespace(sha="a" * 40, card_data={},
            siblings=[SimpleNamespace(rfilename="anime.safetensors")]))
        with patch.dict(sys.modules, {"huggingface_hub": self.hub}):
            with self.assertRaisesRegex(ValueError, "no model_index.json"):
                resolve_base_model({**self.config, "base_model_format": "diffusers"})

    def test_single_file_load_keeps_weight_and_config_revisions_separate(self):
        from safetensors.torch import save_file
        fake_diffusers = ModuleType("diffusers")
        calls = []
        class Pipeline:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                raise AssertionError("checkpoint file must not use the directory loader")
            @staticmethod
            def from_single_file(checkpoint, *, config, local_files_only, torch_dtype,
                                 token, safety_checker, feature_extractor, requires_safety_checker):
                self.assertTrue(Path(checkpoint).is_file())
                self.assertTrue((Path(config) / "model_index.json").is_file())
                calls.append((local_files_only, torch_dtype, token))
                return "loaded-checkpoint"
        fake_diffusers.StableDiffusionPipeline = Pipeline
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights = root / "anime.safetensors"
            save_file({"test": torch.ones(1)}, str(weights))
            (root / "model_index.json").write_text("{}")
            self.hub.snapshot_download = Mock(return_value=str(root))
            self.hub.hf_hub_download = Mock(return_value=str(weights))
            with patch.dict(sys.modules, {"diffusers": fake_diffusers, "huggingface_hub": self.hub}):
                result = load_base_pipeline(self.source, torch.float32)
        self.assertEqual(result, "loaded-checkpoint")
        self.assertEqual(calls, [(True, torch.float32, False)])
        self.assertEqual(self.hub.snapshot_download.call_args.kwargs["revision"], "b" * 40)
        self.assertEqual(self.hub.hf_hub_download.call_args.kwargs["revision"], "a" * 40)
        self.assertEqual(self.hub.snapshot_download.call_args.kwargs["allow_patterns"], CONFIG_FILES)
        self.assertFalse(any(pattern.endswith((".bin", ".safetensors")) for pattern in CONFIG_FILES))

    def test_diffusers_repository_still_uses_directory_loader(self):
        fake_diffusers = ModuleType("diffusers")
        fake_diffusers.StableDiffusionPipeline = SimpleNamespace(from_pretrained=Mock(return_value="directory"))
        self.hub.snapshot_download, self.hub.hf_hub_download = Mock(), Mock()
        source = {"repo_id": "example/directory", "revision": "a" * 40, "format": "diffusers"}
        with patch.dict(sys.modules, {"diffusers": fake_diffusers, "huggingface_hub": self.hub}):
            self.assertEqual(load_base_pipeline(source, torch.float32), "directory")
        self.hub.hf_hub_download.assert_not_called()
        fake_diffusers.StableDiffusionPipeline.from_pretrained.assert_called_once()

    def test_resume_reuses_complete_source_and_rejects_incompatible_selection(self):
        previous = {"base_model_revision": "a" * 40, "base_model_source": self.source}
        self.hub.model_info = Mock(side_effect=AssertionError("resume must retain recorded pins"))
        with patch.dict(sys.modules, {"huggingface_hub": self.hub}):
            self.assertEqual(resolve_base_model(self.config, previous=previous), self.source)
            for field, value in (("base_model", "example/other"), ("base_model_filename", "other.safetensors"),
                                 ("base_model_config_revision", "c" * 40)):
                with self.assertRaises(ValueError):
                    resolve_base_model({**self.config, field: value}, previous=previous)

    def test_image_and_video_builders_reuse_format_aware_base(self):
        fake_diffusers = ModuleType("diffusers")
        fake_diffusers.ControlNetModel = SimpleNamespace(from_pretrained=Mock(return_value="control"))
        fake_diffusers.MotionAdapter = SimpleNamespace(from_pretrained=Mock(return_value="motion"))
        image_pipe, video_pipe = Mock(), Mock()
        image_pipe.to.return_value, video_pipe.to.return_value = image_pipe, video_pipe
        image_class, video_class = Mock(), Mock()
        image_class.from_pipe.return_value, video_class.from_pipe.return_value = image_pipe, video_pipe
        fake_diffusers.StableDiffusionControlNetImg2ImgPipeline = image_class
        fake_diffusers.AnimateDiffVideoToVideoControlNetPipeline = video_class
        config = {"image_pipeline": {"controls": {"depth": {"model": "example/depth"}}},
                  "animatediff": {"frames": 16, "context_stride": 4}}
        root = Path(__file__).resolve().parents[1] / "track_b_diffusers"
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "base_model.json").write_text(json.dumps(self.source))
            for filename, pipeline_class in (("image_pipeline.py", image_class), ("video_animatediff.py", video_class)):
                spec = importlib.util.spec_from_file_location("s2a_inference_contract", root / filename)
                module = importlib.util.module_from_spec(spec)
                with patch.dict(sys.modules, {"diffusers": fake_diffusers}):
                    spec.loader.exec_module(module)
                with patch.object(module, "load_base_pipeline", return_value="base") as load:
                    module.build_pipeline(config, temporary, torch.device("cpu"))
                self.assertEqual(load.call_args.args[0], self.source)
                self.assertEqual(pipeline_class.from_pipe.call_args.args[0], "base")


if __name__ == "__main__":
    unittest.main()
