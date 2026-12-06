"""Checkpoint inference, paired previews, and explicitly per-frame video diagnostics."""

from pathlib import Path
from contextlib import nullcontext
import json
import math
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import torch

from s2a.runtime import atomic_json, load_config, manifest, tracked_run


CYCLE_RUN = "87ec5dfc439c48cabe721c089dd490f4"
LORA_RUN = "135e8752bbdb4487bdd51c6b1d232054"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi"}


def letterbox(image, size):
    """Preserve arbitrary input aspect ratios; return the area to crop after inference."""
    resized = ImageOps.contain(image.convert("RGB"), size, Image.Resampling.LANCZOS)
    left, top = (size[0] - resized.width) // 2, (size[1] - resized.height) // 2
    canvas = Image.new("RGB", size)
    canvas.paste(resized, (left, top))
    return canvas, (left, top, left + resized.width, top + resized.height)


class CyclePredictor:
    def __init__(self, checkpoint, device):
        from track_a_cyclegan.initialization import load_networks
        networks, source = load_networks()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["vendor_revision"] != source["revision"]:
            raise ValueError("Checkpoint architecture revision differs from bundled networks")
        self.model = networks.define_G(3, 3, 64, "resnet_9blocks", norm="instance", use_dropout=False)
        self.model.load_state_dict(state["g_ab"], strict=True)
        self.model.to(device).eval()
        self.device, self.step = device, state["step"]

    @torch.inference_mode()
    def __call__(self, image, seed=3407, scale=1.0):
        canvas, box = letterbox(image, (960, 540))
        pixels = np.array(canvas, copy=True)
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float()[None].to(self.device) / 127.5 - 1
        output = self.model(tensor)[0].float().clamp(-1, 1).cpu().permute(1, 2, 0).numpy()
        generated = Image.fromarray(((output + 1) * 127.5).round().astype(np.uint8))
        return generated.crop(box).resize(image.size, Image.Resampling.LANCZOS)

    @torch.inference_mode()
    def predict_batch(self, images, seeds, scale=1.0, mixed_precision=False):
        fitted = [letterbox(image, (960, 540)) for image in images]
        tensors = [torch.from_numpy(np.array(canvas, copy=True)).permute(2, 0, 1).float() / 127.5 - 1
                   for canvas, _ in fitted]
        context = torch.autocast("cuda", dtype=torch.bfloat16) if mixed_precision and self.device.type == "cuda" else nullcontext()
        with context:
            values = self.model(torch.stack(tensors).to(self.device)).float().clamp(-1, 1).cpu()
        outputs = []
        for value, (_, box), original in zip(values, fitted, images):
            pixels = ((value.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)
            outputs.append(Image.fromarray(pixels).crop(box).resize(original.size, Image.Resampling.LANCZOS))
        return outputs


class DiffusionPredictor:
    def __init__(self, lora_path, device, hf_token=False, strength=.5, steps=30, guidance=7.5, prompt=""):
        from diffusers import StableDiffusionImg2ImgPipeline
        from track_b_diffusers.base_model import load_base_pipeline
        if not 0 < strength <= 1 or steps < 1 or int(strength * steps) < 1:
            raise ValueError("strength * inference_steps must provide at least one denoising step")
        self.source = json.loads((Path(lora_path) / "base_model.json").read_text())
        base = load_base_pipeline(self.source, torch.float32, hf_token)
        self.pipe = StableDiffusionImg2ImgPipeline.from_pipe(base).to(device)
        self.pipe.load_lora_weights(lora_path, adapter_name="s2a")
        self.pipe.enable_vae_slicing()
        self.pipe.set_progress_bar_config(disable=True)
        self.device, self.strength, self.steps, self.guidance = device, strength, steps, guidance
        self.prompt = prompt or "s2a_style, anime screencap, soccer match, players on the pitch, stadium"
        self.negative = load_config("diffusion")["negative_prompt"]

    @torch.inference_mode()
    def __call__(self, image, seed=3407, scale=1.0):
        # The same source, prompt, seed, scheduler, and precision isolate adapter effects.
        if scale == 0:
            self.pipe.disable_lora()
        else:
            self.pipe.enable_lora()
            self.pipe.set_adapters("s2a", adapter_weights=scale)
        canvas, box = letterbox(image, (768, 448))
        generator_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        generated = self.pipe(prompt=self.prompt, negative_prompt=self.negative, image=canvas,
            strength=self.strength, num_inference_steps=self.steps, guidance_scale=self.guidance,
            generator=torch.Generator(device=generator_device).manual_seed(seed)).images[0]
        return generated.crop(box).resize(image.size, Image.Resampling.LANCZOS)

    @torch.inference_mode()
    def predict_batch(self, images, seeds, scale=1.0, mixed_precision=False):
        if len(images) != len(seeds):
            raise ValueError("Every image needs its own deterministic noise seed")
        if scale == 0:
            self.pipe.disable_lora()
        else:
            self.pipe.enable_lora()
            self.pipe.set_adapters("s2a", adapter_weights=scale)
        fitted = [letterbox(image, (768, 448)) for image in images]
        generator_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        generators = [torch.Generator(device=generator_device).manual_seed(seed) for seed in seeds]
        context = torch.autocast("cuda", dtype=torch.bfloat16) if mixed_precision and self.device.type == "cuda" else nullcontext()
        with context:
            generated = self.pipe(prompt=[self.prompt] * len(images), negative_prompt=[self.negative] * len(images),
                image=[canvas for canvas, _ in fitted], strength=self.strength, num_inference_steps=self.steps,
                guidance_scale=self.guidance, generator=generators).images
        return [image.crop(box).resize(original.size, Image.Resampling.LANCZOS)
                for image, (_, box), original in zip(generated, fitted, images)]


def text_diagnostic(predictor, destination, seed):
    """Reproduce training prompts with the adapter disabled/enabled, without image inputs."""
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pipe(predictor.pipe)
    frames = {}
    prompts = load_config("diffusion")["validation_prompts"]
    for name, enabled in (("base_text2img", False), ("lora_text2img", True)):
        (pipe.enable_lora if enabled else pipe.disable_lora)()
        if enabled:
            pipe.set_adapters("s2a", adapter_weights=1.0)
        directory = destination / name
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, prompt in enumerate(prompts):
            device = predictor.device if predictor.device.type == "cuda" else torch.device("cpu")
            image = pipe(prompt, negative_prompt=predictor.negative, width=768, height=448,
                num_inference_steps=20, generator=torch.Generator(device=device).manual_seed(seed + index)).images[0]
            path = directory / f"{index:02d}.png"
            image.save(path)
            rows.append({"image_path": str(path), "prompt": prompt, "seed": seed + index})
        frames[name] = pd.DataFrame(rows)
        frames[name].to_csv(directory / "prompts.csv", index=False)
    paired_grid(frames["base_text2img"], {"LoRA text-to-image": frames["lora_text2img"]},
                destination / "text_comparison.png", first_label="base text-to-image")
    return str(destination / "text_comparison.png")


def input_frames(data, input_path="", frames_per_clip=4):
    if not input_path:
        # Exactly the same input selection as the completed baseline evaluation.
        return manifest(data.prepared, "testA").groupby("clip_id", group_keys=False).head(frames_per_clip).copy()
    path = Path(input_path).expanduser()
    paths = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if path.is_dir() else [path]
    if not paths or any(not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES for p in paths):
        raise ValueError("input_path must be an image, an image directory, or a supported video")
    return pd.DataFrame([{"image_path": str(p), "clip_id": f"custom_{index:05d}",
                         "scene_index": 0, "timestamp_s": 0.0, "shot_type": "custom"}
                        for index, p in enumerate(paths)])


def predict_frames(predictor, frames, destination, seed, scale=1.0):
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    milestones = {math.ceil(len(frames) * q / 4) for q in range(1, 5)}
    for index, row in enumerate(frames.to_dict("records")):
        with Image.open(row["image_path"]) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
        started = time.perf_counter()
        generated = predictor(source, seed=seed + index, scale=scale)
        seconds = time.perf_counter() - started
        path = destination / f"{index:05d}.png"
        generated.save(path)
        records.append({**row, "input_path": row["image_path"], "image_path": str(path), "inference_seconds": seconds})
        if index + 1 in milestones:
            print(json.dumps({"event": "inference_progress", "method": destination.name,
                              "frames": index + 1, "total": len(frames)}), flush=True)
    output = pd.DataFrame(records)
    output.to_csv(destination / "outputs.csv", index=False)
    return output


def paired_grid(frames, outputs, destination, limit=8, first_label="input"):
    columns = [first_label, *outputs]
    width, height, label_height = 320, 180, 24
    rows = min(limit, len(frames))
    sheet = Image.new("RGB", (len(columns) * width, rows * (height + label_height)))
    draw = ImageDraw.Draw(sheet)
    for row_index in range(rows):
        paths = [frames.iloc[row_index].image_path] + [frame.iloc[row_index].image_path for frame in outputs.values()]
        for column, (label, path) in enumerate(zip(columns, paths)):
            with Image.open(path) as opened:
                thumbnail = ImageOps.pad(opened.convert("RGB"), (width, height))
            x, y = column * width, row_index * (height + label_height)
            sheet.paste(thumbnail, (x, y))
            draw.text((x + 3, y + height + 3), f"{row_index:03d} {label}", fill="white")
    sheet.save(destination)


def video_sample_indices(source_fps, start_s, duration_s, temporal_fps):
    if not all(math.isfinite(x) for x in (source_fps, start_s, duration_s, temporal_fps)):
        raise ValueError("Video timing must be finite")
    if source_fps <= 0 or start_s < 0 or duration_s <= 0 or temporal_fps <= 0:
        raise ValueError("Video fps/duration must be positive and start_s nonnegative")
    return [int(math.floor((start_s + index / temporal_fps) * source_fps + .5 + 1e-9))
            for index in range(math.ceil(duration_s * temporal_fps))]


def predict_video(predictor, source_path, destination, seed=3407, scale=1.0,
                  start_s=0.0, duration_s=3.0, temporal_fps=12, fps_mode="twos"):
    """Diagnostic per-frame baseline. No temporal attention or motion conditioning is applied."""
    import imageio_ffmpeg
    from data_prep.overlays import overlay_mask, remove_overlay, restore_overlay
    if fps_mode not in {"twos", "native12"}:
        raise ValueError("Diagnostic video supports twos and native12 only")
    destination.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="s2a-video-") as temporary:
        scratch = Path(temporary)
        # Read and write locally; avoid decoding each remote video frame through FUSE.
        local_source = scratch / ("source" + Path(source_path).suffix)
        shutil.copyfile(source_path, local_source)
        capture = cv2.VideoCapture(str(local_source))
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        indices = video_sample_indices(source_fps, start_s, duration_s, temporal_fps)
        wanted = set(indices)
        decoded, current = {}, 0
        try:
            while current <= max(indices):
                ok, frame = capture.read()
                if not ok:
                    break
                if current in wanted:
                    decoded[current] = cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2RGB)
                current += 1
        finally:
            capture.release()
        samples = [(i, decoded[i]) for i in indices if i in decoded]
        if not samples:
            raise ValueError("No video frames exist in the requested time interval")
        mask = overlay_mask([frame for _, frame in samples[:16]]) if len(samples) > 1 else np.zeros((540, 960), np.uint8)
        repeat = 2 if fps_mode == "twos" else 1
        encoded_fps = temporal_fps * repeat
        writers = {}
        for name, size in (("output", (960, 540)), ("comparison", (1920, 540))):
            writer = imageio_ffmpeg.write_frames(str(scratch / f"{name}.mp4"), size,
                fps=encoded_fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1,
                output_params=["-crf", "18"])
            writer.send(None)
            writers[name] = writer
        records = []
        try:
            for index, (source_index, source) in enumerate(samples):
                clean = Image.fromarray(remove_overlay(source, mask))
                # A fixed seed holds the noise realization fixed; it does not enforce motion consistency.
                predicted = np.asarray(predictor(clean, seed=seed, scale=scale))
                generated = restore_overlay(source, predicted, mask)
                for _ in range(repeat):
                    writers["output"].send(np.ascontiguousarray(generated))
                    writers["comparison"].send(np.ascontiguousarray(np.concatenate([source, generated], axis=1)))
                if index % max(1, len(samples) // 8) == 0:
                    Image.fromarray(source).save(destination / f"input_{index:04d}.png")
                    Image.fromarray(generated).save(destination / f"output_{index:04d}.png")
                records.append({"frame": index, "source_frame": source_index, "timestamp_s": source_index / source_fps})
        finally:
            for writer in writers.values():
                writer.close()
        duration = len(samples) / temporal_fps
        for name in writers:
            target = destination / f"{name}.mp4"
            # Optional audio is copied, not re-encoded; the baseline operates only on pixels.
            command = [ffmpeg, "-y", "-i", str(scratch / f"{name}.mp4"), "-ss", str(start_s),
                       "-i", str(local_source), "-map", "0:v:0", "-map", "1:a:0?", "-t", str(duration),
                       "-c", "copy", "-movflags", "+faststart", str(scratch / f"{name}_audio.mp4")]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"Video audio remux failed: {result.stderr[-1500:]}")
            shutil.copyfile(scratch / f"{name}_audio.mp4", target)
    result = {"source_path": str(source_path), "start_s": start_s, "duration_s": duration,
              "unique_frames": len(samples), "temporal_fps": temporal_fps, "encoded_fps": encoded_fps,
              "method": "independent-frame baseline; no temporal model", "fixed_seed": seed,
              "output": str(destination / "output.mp4"), "comparison": str(destination / "comparison.mp4")}
    pd.DataFrame(records).to_csv(destination / "frames.csv", index=False)
    atomic_json(destination / "video.json", result)
    return result


def run_testing(data, device, track, options, hf_token=False):
    """Use the same paths and return contract locally and in Databricks."""
    config = {**options, "track": track, "seed": int(options.get("seed", 3407))}
    seed = config["seed"]
    checkpoint = options.get("checkpoint") or str(data.artifacts / "runs/cyclegan" / CYCLE_RUN / "checkpoints/latest.pt")
    lora_path = options.get("lora_path") or str(data.artifacts / "runs/diffusion" / LORA_RUN / "checkpoints/step_003000")
    config.update({"checkpoint": checkpoint if track == "cyclegan" else "", "lora_path": lora_path if track == "diffusion" else "",
                   "pipeline": "CycleGAN g_ab" if track == "cyclegan" else "SD1.5 img2img diagnostic; no ControlNet"})
    selected = options.get("input_path", "")
    video_input = bool(selected) and Path(selected).suffix.lower() in VIDEO_SUFFIXES
    truth = lambda key, default="false": str(options.get(key, default)).lower() == "true"
    run_started = time.perf_counter()
    with tracked_run(data, f"testing_{track}", config, f"{track}-checkpoint-evaluation") as (mlflow, output):
        if track == "cyclegan":
            predictor = CyclePredictor(checkpoint, device)
            methods = {"cyclegan": 1.0}
            mlflow.log_param("checkpoint_step", predictor.step)
        elif track == "diffusion":
            predictor = DiffusionPredictor(lora_path, device, hf_token,
                strength=float(options.get("strength", .5)), steps=int(options.get("inference_steps", 30)),
                guidance=float(options.get("guidance_scale", 7.5)), prompt=options.get("prompt", ""))
            methods = {"diffusion_lora": float(options.get("lora_scale", 1.0))}
            if truth("compare_base", "true") and not video_input:
                methods = {"diffusion_base": 0.0, **methods}
        else:
            raise ValueError("track must be cyclegan or diffusion")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        mlflow.log_params({"pipeline": config["pipeline"], "input_path": selected or "frozen testA",
                           "seed": seed, "lora_scale": options.get("lora_scale", "1.0")})
        result = {"run_id": mlflow.active_run().info.run_id, "directory": str(output), "pipeline": config["pipeline"]}
        if video_input:
            name, scale = next(iter(methods.items()))
            result["video"] = predict_video(predictor, selected, output / "video", seed, scale,
                float(options.get("start_s", 0)), float(options.get("duration_s", 3)),
                int(options.get("temporal_fps", load_config("global")["temporal_fps"])))
        else:
            frames = input_frames(data, selected, int(options.get("frames_per_clip", 4)))
            if selected:
                inputs = output / "inputs"
                inputs.mkdir()
                frames["original_path"] = frames.image_path
                for index, row in frames.iterrows():
                    with Image.open(row.image_path) as image:
                        normalized = ImageOps.exif_transpose(image).convert("RGB")
                        path = inputs / f"{index:05d}.png"
                        normalized.save(path)
                    frames.loc[index, "image_path"] = str(path)
            frames.to_csv(output / "inputs.csv", index=False)
            mlflow.log_artifact(str(output / "inputs.csv"))
            predictions = {name: predict_frames(predictor, frames, output / name, seed, scale)
                           for name, scale in methods.items()}
            paired_grid(frames, predictions, output / "comparison.png", limit=16)
            mlflow.log_artifact(str(output / "comparison.png"))
            result["comparison"] = str(output / "comparison.png")
            result["manifests"] = {name: str(output / name / "outputs.csv") for name in methods}
            if track == "diffusion" and not selected and truth("text_diagnostic", "true"):
                result["text_diagnostic"] = text_diagnostic(predictor, output, seed)
                mlflow.log_artifact(result["text_diagnostic"])
            if truth("preview_video") and not selected:
                candidates = frames.loc[frames.shot_type == "wide"]
                chosen = candidates.iloc[0] if len(candidates) else frames.iloc[0]
                name, scale = list(methods.items())[-1]
                start_s = float(chosen.timestamp_s)
                duration_s = min(float(options.get("duration_s", 3)), 8.0 - start_s)
                result["video"] = predict_video(predictor, chosen.source_path, output / "video", seed, scale,
                    start_s=start_s, duration_s=duration_s,
                    temporal_fps=load_config("global")["temporal_fps"])
            if truth("evaluate", "true"):
                from eval.metrics import EvaluationModels, evaluate_frames
                models = EvaluationModels(device)
                reference = manifest(data.prepared, "testB")
                result["metrics"] = {}
                for name, predicted in predictions.items():
                    from s2a.runtime import seed_everything
                    seed_everything(seed)
                    metrics = evaluate_frames(predicted, reference, device, output / name / "metrics.json", models=models)
                    metrics["overall"]["seconds_per_frame"] = float(predicted.inference_seconds.mean())
                    atomic_json(output / name / "metrics.json", metrics)
                    mlflow.log_artifact(str(output / name / "metrics.json"), name)
                    mlflow.log_metrics({f"{name}_{key}": value for key, value in metrics["overall"].items()
                                        if isinstance(value, (int, float))})
                    result["metrics"][name] = metrics
                result["temporal_metric_limit"] = "Prepared sparse stills; dense video preview is not scored here"
        result["elapsed_seconds"] = time.perf_counter() - run_started
        mlflow.log_metric("elapsed_seconds", result["elapsed_seconds"])
        if device.type == "cuda":
            result["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
            mlflow.log_metric("peak_gpu_bytes", result["peak_gpu_bytes"])
        atomic_json(output / "result.json", result)
        mlflow.log_artifact(str(output / "result.json"))
        if "video" in result:
            mlflow.log_artifact(result["video"]["comparison"], "video")
        return result
