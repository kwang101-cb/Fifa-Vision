"""Keep submission weights separate from base downloads and resume checkpoints."""
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_model_artifacts import download_base, write_manifest


def package(root):
    source = {"repo_id": "example/anime", "revision": "a" * 40, "filename": "base.safetensors",
              "config_repo_id": "example/config", "config_revision": "b" * 40}
    files = {"cyclegan/config.json": json.dumps({"step": 21345}),
             "diffusion/lora/base_model.json": json.dumps(source),
             "cyclegan/generator.safetensors": "final-generator",
             "diffusion/lora/pytorch_lora_weights.safetensors": "final-adapter",
             "requirements.txt": "safetensors==0.6.2\n"}
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return source


def test_manifest_excludes_training_state_base_weights_and_local_records(tmp_path):
    package(tmp_path)
    for name in ("cyclegan/training_checkpoint.pt", "diffusion/base/base.safetensors",
                 "validation.json", "diffusion/sd15_config/.cache/download.lock"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("excluded")
    manifest = write_manifest(tmp_path)
    paths = {entry["path"] for entry in manifest["files"]}
    assert paths == {"cyclegan/config.json", "cyclegan/generator.safetensors", "requirements.txt",
                     "diffusion/lora/base_model.json", "diffusion/lora/pytorch_lora_weights.safetensors"}
    assert manifest["external_dependencies"][0]["included_in_submission"] is False
    assert manifest["trained_weight_bytes"] == len("final-generator") + len("final-adapter")
    for entry in manifest["files"]:
        assert entry["sha256"] == hashlib.sha256((tmp_path / entry["path"]).read_bytes()).hexdigest()


def test_base_only_download_uses_public_pinned_sources_without_databricks(tmp_path):
    source = package(tmp_path)
    hub = ModuleType("huggingface_hub")
    hub.hf_hub_download = Mock()
    hub.snapshot_download = Mock()
    with patch.dict(sys.modules, {"huggingface_hub": hub}), \
            patch("subprocess.run", side_effect=AssertionError("Databricks must not be called")):
        assert download_base(tmp_path) == source
    checkpoint = hub.hf_hub_download.call_args_list[0]
    assert checkpoint.args == (source["repo_id"], source["filename"])
    assert checkpoint.kwargs["revision"] == source["revision"]
    assert checkpoint.kwargs["token"] is False
    configs = hub.snapshot_download.call_args
    assert configs.args == (source["config_repo_id"],)
    assert configs.kwargs["revision"] == source["config_revision"]
    assert configs.kwargs["token"] is False
