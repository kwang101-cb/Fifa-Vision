"""Guard expensive inference and the offline package's architecture contract."""
import json
from pathlib import Path
import sys

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import style_transfer as ST


@pytest.mark.parametrize("settings", [
    {"strength": .1, "steps": 1},
    {"seed": float("nan")},
    {"scale": 3},
])
def test_reject_bad_denoising_settings_before_allocating_model(monkeypatch, settings):
    engine = ST.StyleEngine()
    monkeypatch.setattr(engine, "_load", lambda *args: pytest.fail("Invalid input allocated a model"))
    with pytest.raises(ValueError):
        engine.render("diffusion_lora", image=Image.new("RGB", (32, 32)), **settings)


@pytest.mark.parametrize("timing", [
    {"duration_s": 7}, {"start_s": -1}, {"fps": 3}, {"duration_s": float("nan")},
])
def test_bound_video_requests_before_allocating_model(monkeypatch, timing):
    engine = ST.StyleEngine()
    monkeypatch.setattr(engine, "_load", lambda *args: pytest.fail("Invalid video allocated a model"))
    with pytest.raises(ValueError):
        engine.render("cyclegan", video="example.mp4", **timing)


def test_missing_configs_cannot_report_offline_package_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(ST, "ARTIFACTS", tmp_path)
    lora = tmp_path / "diffusion/lora"
    lora.mkdir(parents=True)
    (lora / "base_model.json").write_text(json.dumps({"filename": "base.safetensors"}))
    required = ST.required_files("diffusion_lora")
    assert tmp_path / "diffusion/base/base.safetensors" in required
    assert tmp_path / "diffusion/sd15_config/tokenizer/vocab.json" in required
    assert "missing" in ST.status_markdown()


def test_architecture_revision_mismatch_rejected_before_reading_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(ST, "ARTIFACTS", tmp_path)
    cycle = tmp_path / "cyclegan"
    cycle.mkdir()
    (cycle / "config.json").write_text(json.dumps({"vendor_revision": "different-revision"}))
    with pytest.raises(ValueError, match="architecture revision"):
        ST.CycleModel("cpu")
