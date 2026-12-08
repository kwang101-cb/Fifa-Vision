"""Private local inference using the project's exported, final trained weights.

Imports and model allocation are lazy. One model stays resident at a time; all
inference is serialized because LoRA settings and the device cache are shared.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "3-Modeling" / "style-transfer"
ARTIFACTS = Path(os.environ.get("STYLE_TRANSFER_ARTIFACTS_DIR", PROJECT / "model_artifacts")).expanduser().resolve()
OUTPUTS = HERE / "outputs"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

METHODS = [("CycleGAN · final trained generator", "cyclegan"),
           ("Diffusion · final trained LoRA", "diffusion_lora"),
           ("Diffusion · anime base (comparison)", "diffusion_base")]
DEFAULT_PROMPT = "s2a_style, anime screencap, soccer match, players on the pitch, stadium"
NEGATIVE_PROMPT = "photo, realistic, 3d render, blurry, deformed, extra limbs, text, watermark"


def set_device(requested=None):
    import torch
    name = requested or os.environ.get("STYLE_TRANSFER_DEVICE", "auto")
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name not in {"cuda", "cuda:0", "mps", "cpu"}:
        raise ValueError("STYLE_TRANSFER_DEVICE must be auto, cuda:0, mps, or cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was selected but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was selected but is unavailable")
    return device


def required_files(method):
    if method == "cyclegan":
        return [ARTIFACTS / "cyclegan" / name for name in ("generator.safetensors", "config.json")]
    if method not in {"diffusion_lora", "diffusion_base"}:
        raise ValueError("Select one of the available style-transfer models")
    from track_b_diffusers.base_model import REQUIRED_CONFIG_FILES
    files = [ARTIFACTS / "diffusion/lora/base_model.json",
             ARTIFACTS / "diffusion/lora/pytorch_lora_weights.safetensors"]
    files += [ARTIFACTS / "diffusion/sd15_config" / name for name in sorted(REQUIRED_CONFIG_FILES)]
    source = files[0]
    if source.is_file():
        files.append(ARTIFACTS / "diffusion/base" / json.loads(source.read_text())["filename"])
    return files


def status_markdown():
    rows = []
    for label, method in METHODS[:2]:
        missing = [str(path.relative_to(ARTIFACTS)) for path in required_files(method) if not path.is_file()]
        rows.append(f"**{label}:** " + ("ready" if not missing else "missing " + ", ".join(missing)))
    return " · ".join(rows) + ". Models load on first use. Apple Silicon uses MPS; NVIDIA uses CUDA."


class CycleModel:
    def __init__(self, device):
        from safetensors.torch import load_file
        from track_a_cyclegan.initialization import load_networks
        networks, source = load_networks()
        config = json.loads((ARTIFACTS / "cyclegan/config.json").read_text())
        if config["vendor_revision"] != source["revision"]:
            raise ValueError("CycleGAN package requires a different architecture revision")
        self.model = networks.define_G(3, 3, 64, "resnet_9blocks", norm="instance", use_dropout=False)
        self.model.load_state_dict(load_file(str(ARTIFACTS / "cyclegan/generator.safetensors")), strict=True)
        self.model.to(device).eval()
        self.device = device

    def __call__(self, image, seed=3407, scale=1.0):
        import numpy as np
        import torch
        from s2a.predict import letterbox
        with torch.inference_mode():
            canvas, box = letterbox(image, (960, 540))
            pixels = torch.from_numpy(np.array(canvas, copy=True)).permute(2, 0, 1)[None]
            output = self.model(pixels.to(self.device, dtype=torch.float32) / 127.5 - 1)[0]
            output = output.float().clamp(-1, 1).cpu().permute(1, 2, 0).numpy()
            generated = Image.fromarray(((output + 1) * 127.5).round().astype(np.uint8))
            return generated.crop(box).resize(image.size, Image.Resampling.LANCZOS)


class DiffusionModel:
    def __init__(self, device):
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
        root = ARTIFACTS / "diffusion"
        source = json.loads((root / "lora/base_model.json").read_text())
        base = StableDiffusionPipeline.from_single_file(
            str(root / "base" / source["filename"]), config=str(root / "sd15_config"),
            torch_dtype=torch.float32, local_files_only=True, token=False,
            safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        self.pipe = StableDiffusionImg2ImgPipeline.from_pipe(base).to(device)
        self.pipe.load_lora_weights(str(root / "lora"), weight_name="pytorch_lora_weights.safetensors",
                                    adapter_name="s2a", local_files_only=True)
        self.pipe.enable_vae_slicing()
        self.pipe.set_progress_bar_config(disable=True)
        self.device = device
        self.strength, self.steps, self.guidance = .5, 30, 7.5

    def __call__(self, image, seed=3407, scale=1.0):
        import torch
        from contextlib import nullcontext
        from s2a.predict import letterbox
        if scale == 0:
            self.pipe.disable_lora()
        else:
            self.pipe.enable_lora()
            self.pipe.set_adapters("s2a", adapter_weights=scale)
        canvas, box = letterbox(image, (768, 448))
        generator = torch.Generator(device=self.device if self.device.type == "cuda" else "cpu").manual_seed(seed)
        mixed = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        context = torch.autocast("cuda", dtype=torch.bfloat16) if mixed else nullcontext()
        with torch.inference_mode(), context:
            result = self.pipe(prompt=DEFAULT_PROMPT, negative_prompt=NEGATIVE_PROMPT, image=canvas,
                               strength=self.strength, num_inference_steps=self.steps,
                               guidance_scale=self.guidance, generator=generator).images[0]
        return result.crop(box).resize(image.size, Image.Resampling.LANCZOS)


def comparison_image(source, result):
    canvas = Image.new("RGB", (source.width * 2, source.height + 26), "black")
    canvas.paste(source, (0, 26))
    canvas.paste(result, (source.width, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), "Original", fill="white")
    draw.text((source.width + 6, 6), "Stylized", fill="white")
    return canvas


def validate_options(method, strength, steps, guidance, scale, seed):
    import math
    required_files(method)
    if not all(math.isfinite(float(value)) for value in (strength, steps, guidance, scale, seed)):
        raise ValueError("Inference settings must be finite")
    if not 1 <= int(steps) <= 60 or not .1 <= float(strength) <= 1 or int(float(strength) * int(steps)) < 1:
        raise ValueError("Strength × denoising steps must provide at least one step (maximum 60 steps)")
    if not 0 <= float(scale) <= 2 or not 0 <= float(guidance) <= 20 or not 0 <= int(seed) < 2**32:
        raise ValueError("LoRA weight, guidance, or seed is outside the supported range")


class StyleEngine:
    def __init__(self):
        self.lock = threading.RLock()
        self.model = None
        self.family = None

    def _load(self, method, progress):
        missing = [str(path) for path in required_files(method) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Model artifacts are missing. Run export_model_artifacts.py. Missing: " + ", ".join(missing))
        family = "cyclegan" if method == "cyclegan" else "diffusion"
        if self.family != family:
            import torch
            self.model = None
            self.family = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            progress(0, desc=f"Loading {family} weights")
            device = set_device()
            self.model = CycleModel(device) if family == "cyclegan" else DiffusionModel(device)
            self.family = family
        return self.model

    def render(self, method, image=None, video=None, strength=.5, steps=30, guidance=7.5,
               scale=1., seed=3407, start_s=0., duration_s=2., fps=4, progress=None):
        progress = progress or (lambda *args, **kwargs: None)
        validate_options(method, strength, steps, guidance, scale, seed)
        if image is None and not video:
            raise ValueError("Upload an image or a video first")
        if image is not None and video:
            raise ValueError("Choose one input: an image or a video")
        import math
        if video and (not all(math.isfinite(float(value)) for value in (duration_s, start_s, fps))
                      or not 0 < float(duration_s) <= 6 or float(start_s) < 0 or float(fps) not in {2, 4, 6, 12}):
            raise ValueError("Choose 0–6 seconds of video and 2, 4, 6, or 12 unique frames/second")
        with self.lock:
            started = time.perf_counter()
            model = self._load(method, progress)
            load_seconds = time.perf_counter() - started
            if self.family == "diffusion":
                model.strength, model.steps, model.guidance = float(strength), int(steps), float(guidance)
            scale = 0. if method == "diffusion_base" else float(scale)
            destination = OUTPUTS / uuid.uuid4().hex
            destination.mkdir(parents=True)
            predicted_at = time.perf_counter()
            metadata = {"method": method, "device": str(model.device), "seed": int(seed),
                        "load_seconds": load_seconds, "strength": strength, "steps": steps,
                        "guidance": guidance, "lora_scale": scale,
                        "artifacts": str(ARTIFACTS), "pipeline": "independent-frame image baseline"}
            if image is not None:
                source = ImageOps.exif_transpose(image).convert("RGB")
                source.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
                progress(.2, desc="Stylizing image")
                result = model(source, seed=int(seed), scale=scale)
                source.save(destination / "input.png")
                result.save(destination / "output.png")
                comparison_image(source, result).save(destination / "comparison.png")
                metadata.update({"output": str(destination / "output.png"),
                                 "comparison": str(destination / "comparison.png"), "unique_frames": 1})
            else:
                from s2a.predict import predict_video
                count = 0
                total = max(1, math.ceil(float(duration_s) * int(fps)))

                def predict_frame(frame, seed, scale):
                    nonlocal count
                    result = model(frame, seed=seed, scale=scale)
                    count += 1
                    progress(count / total, desc=f"Stylized frame {count}/{total}")
                    return result

                video_result = predict_video(predict_frame, str(video), destination,
                                             seed=int(seed), scale=scale, start_s=float(start_s),
                                             duration_s=float(duration_s), temporal_fps=int(fps))
                metadata.update({key: value for key, value in video_result.items() if key != "method"})
                metadata["video_pipeline"] = video_result["method"]
            metadata["inference_seconds"] = time.perf_counter() - predicted_at
            metadata["total_seconds"] = time.perf_counter() - started
            log = destination / "inference.json"
            log.write_text(json.dumps(metadata, indent=2) + "\n")
            progress(1, desc="Complete")
            return metadata


ENGINE = StyleEngine()
