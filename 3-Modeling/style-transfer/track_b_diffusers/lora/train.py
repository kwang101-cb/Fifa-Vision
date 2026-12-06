"""Train SD1.5 UNet attention LoRA weights with resumable optimizer state."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from eval.contact_sheet import contact_sheet
from track_b_diffusers.base_model import load_base_pipeline, resolve_base_model
from s2a.runtime import (atomic_json, benchmark_result, capture_rng_state, restore_rng_state,
                         save_checkpoint, seed_everything, tracked_run)


class CaptionedStills(Dataset):
    def __init__(self, manifest_path: Path, approved_only: bool, seed: int, buckets: list,
                 shot_types=None):
        self.rows = pd.read_csv(manifest_path)
        self.reviewed = approved_only
        self.shot_filter = list(shot_types or [])
        if set(self.shot_filter) - {"wide", "medium", "closeup", "crowd"}:
            raise ValueError("training_shot_types must use wide, medium, closeup, and/or crowd")
        if approved_only:
            self.rows = self.rows.loc[self.rows.approved.astype(str).str.lower().isin({"true", "1"})]
        if self.shot_filter:
            self.rows = self.rows.loc[self.rows.shot_type.isin(self.shot_filter)]
        if self.rows.empty:
            raise ValueError("The LoRA manifest has no usable images after approval/shot filtering")
        if approved_only and not 150 <= len(self.rows) <= 300:
            raise ValueError("Full LoRA training requires 150–300 approved stills after shot filtering.")
        self.shot_counts = {str(key): int(value) for key, value in self.rows.shot_type.value_counts().items()}
        self.closeup_fraction = float((self.rows.shot_type == "closeup").mean())
        if not self.rows.caption.str.startswith("s2a_style,").all():
            raise ValueError("Each LoRA caption must start with 's2a_style,'")
        self.buckets = [tuple(size) for size in buckets]
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,) * 3, (.5,) * 3)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(row.image_path) as image:
            image = image.convert("RGB")
            ratio = image.width / image.height
            size = min(self.buckets, key=lambda bucket: abs(np.log(ratio / (bucket[0] / bucket[1]))))
            pixels = self.transform(ImageOps.fit(image, size, method=Image.Resampling.LANCZOS))
        return pixels, row.caption


def training_manifest(prepared: Path, mode: str, allow_unreviewed_data: bool = False) -> tuple[Path, bool]:
    """Keep review status honest when the owner elects to train on candidates."""
    if mode not in {"benchmark", "train"}:
        raise ValueError("LoRA mode must be benchmark or train")
    reviewed = mode == "train" and not allow_unreviewed_data
    return prepared / ("lora_curated.csv" if reviewed else "lora_candidates.csv"), reviewed


def train_lora(data, config: dict, device, mode: str = "benchmark", resume: str = "", hf_token=False) -> dict:
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from diffusers.optimization import get_scheduler
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

    if mode not in {"benchmark", "train"}:
        raise ValueError("LoRA mode must be benchmark or train")
    seed_everything(config["seed"])
    options = config["style_lora"]
    manifest_path, reviewed = training_manifest(data.prepared, mode, options.get("allow_unreviewed_data", False))
    dataset = CaptionedStills(manifest_path, reviewed, config["seed"], options["buckets"],
        shot_types=options.get("training_shot_types"))
    state = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    with tracked_run(data, "diffusion", config, f"style-lora-{mode}") as (mlflow, output):
        source = resolve_base_model(config, hf_token, previous=state)
        revision = source["revision"]
        atomic_json(output / "base_model.json", source)
        mlflow.log_artifact(str(output / "base_model.json"))
        mlflow.set_tag("base_model_license", source["license"])
        mlflow.log_params({"base_model": config["base_model"], "base_model_revision": revision,
                           "base_model_format": source["format"],
                           "base_model_filename": source.get("filename", "diffusers directory"),
                           "base_config_revision": source.get("config_revision", revision),
                           "rank": options["rank"], "reviewed_data": dataset.reviewed,
                           "allow_unreviewed_data": options.get("allow_unreviewed_data", False),
                           "training_manifest": str(manifest_path),
                           "training_images": len(dataset),
                           "training_shot_types": ",".join(dataset.shot_filter) or "all",
                           "unique_training_images": dataset.rows.image_path.nunique()})
        mlflow.log_metrics({"training_closeup_fraction": dataset.closeup_fraction,
                           **{f"training_images_{label}": count for label, count in dataset.shot_counts.items()}})
        dataset.rows.to_csv(output / "training_manifest.csv", index=False)
        mlflow.log_artifact(str(output / "training_manifest.csv"))
        print(f"Loading {source['repo_id']} as {source['format']}: {source.get('filename', 'Diffusers directory')}",
              flush=True)
        load_started = time.perf_counter()
        pipe = load_base_pipeline(source, torch.float32, hf_token)
        mlflow.log_metric("base_model_load_seconds", time.perf_counter() - load_started)
        print("Base model loaded; initializing LoRA training.", flush=True)
        pipe.vae.requires_grad_(False)
        pipe.text_encoder.requires_grad_(False)
        pipe.unet.requires_grad_(False)
        pipe.unet.add_adapter(LoraConfig(r=options["rank"], lora_alpha=options["rank"],
            init_lora_weights="gaussian", target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        pipe.to(device)
        pipe.unet.train()
        if options["gradient_checkpointing"]:
            pipe.unet.enable_gradient_checkpointing()
        trainable = [parameter for parameter in pipe.unet.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=options["learning_rate"], weight_decay=.01)
        lr_scheduler = get_scheduler("constant_with_warmup", optimizer=optimizer,
                                     num_warmup_steps=options["warmup_steps"])
        noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        step, epoch, next_batch, resume_rng = 0, 0, 0, None
        if state is not None:
            set_peft_model_state_dict(pipe.unet, state["lora"])
            optimizer.load_state_dict(state["optimizer"])
            lr_scheduler.load_state_dict(state["lr_scheduler"])
            step, epoch = state["step"], state["epoch"]
            next_batch = state.get("next_batch", 0)
            resume_rng = state.get("rng")
        target_steps = options["target_steps"]
        mlflow.log_params({"run_mode": mode, "resume_checkpoint": resume or "none",
                           "start_step": step, "target_steps": target_steps,
                           "max_run_seconds": config["max_run_seconds"]})
        start_step, started = step, time.perf_counter()
        accumulation = options["gradient_accumulation_steps"]
        optimizer.zero_grad(set_to_none=True)
        microstep, accumulated_loss = 0, 0.0
        result, stop_reason = {}, "target_steps_complete"
        checkpoint = output / "checkpoints" / "latest.pt"

        def save():
            lora = get_peft_model_state_dict(pipe.unet)
            save_checkpoint(checkpoint, {"lora": lora, "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(), "step": step, "epoch": epoch,
                "next_batch": next_batch, "rng": capture_rng_state(),
                "base_model_revision": revision, "base_model_source": source, "config": config})
            lora_path = output / "checkpoints" / f"step_{step:06d}"
            StableDiffusionPipeline.save_lora_weights(str(lora_path),
                unet_lora_layers=convert_state_dict_to_diffusers(lora), safe_serialization=True)
            atomic_json(lora_path / "base_model.json", source)
            mlflow.set_tags({"checkpoint_path": str(checkpoint), "lora_path": str(lora_path)})
            return lora_path

        while step < target_steps:
            generator = torch.Generator().manual_seed(config["seed"] + epoch)
            order = torch.randperm(len(dataset), generator=generator).tolist()
            loader = DataLoader(dataset, batch_size=1, sampler=order[next_batch:], num_workers=0,
                                generator=generator)
            if resume_rng is not None:
                restore_rng_state(resume_rng)
                resume_rng = None
            for batch_index, (pixels, captions) in enumerate(loader, start=next_batch):
                next_batch = batch_index + 1
                pixels = pixels.to(device)
                tokens = pipe.tokenizer(list(captions), max_length=pipe.tokenizer.model_max_length,
                    padding="max_length", truncation=True, return_tensors="pt").input_ids.to(device)
                with torch.no_grad():
                    latents = pipe.vae.encode(pixels).latent_dist.sample() * pipe.vae.config.scaling_factor
                    hidden = pipe.text_encoder(tokens)[0]
                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                           (latents.shape[0],), device=device)
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                target = noise_scheduler.get_velocity(latents, noise, timesteps) \
                    if noise_scheduler.config.prediction_type == "v_prediction" else noise
                autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
                with autocast:
                    prediction = pipe.unet(noisy, timesteps, encoder_hidden_states=hidden).sample
                    loss = F.mse_loss(prediction.float(), target.float())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite LoRA loss at step {step}")
                (loss / accumulation).backward()
                accumulated_loss += float(loss.detach()) / accumulation
                microstep += 1
                if microstep % accumulation:
                    continue
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                mlflow.log_metrics({"loss": accumulated_loss, "learning_rate": lr_scheduler.get_last_lr()[0]}, step=step)
                accumulated_loss = 0.0
                if step % options["checkpoint_every"] == 0:
                    save()
                completed = step - start_step
                if completed == config["benchmark_steps"]:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        mlflow.log_metric("peak_gpu_bytes", torch.cuda.max_memory_allocated(device))
                    result = benchmark_result(mlflow, completed, time.perf_counter() - started, target_steps - start_step)
                    if mode == "benchmark" or (result["projected_wall_seconds"] > 7200 and not config["allow_long_run"]):
                        stop_reason = "benchmark_complete" if mode == "benchmark" else "long_run_approval_required"
                        break
                if step >= target_steps or time.perf_counter() - started >= config["max_run_seconds"]:
                    stop_reason = "target_steps_complete" if step >= target_steps else "time_budget_reached"
                    break
            else:
                epoch += 1
                next_batch = 0
                continue
            break
        if not result and step > start_step:
            result = benchmark_result(mlflow, step - start_step, time.perf_counter() - started, target_steps - start_step)
        elapsed_training = time.perf_counter() - started
        mlflow.log_metrics({"completed_optimizer_steps": step - start_step,
                            "training_elapsed_seconds": elapsed_training})
        lora_path = save()
        pipe.unet.eval()
        paths = []
        with torch.inference_mode():
            for index, prompt in enumerate(config["validation_prompts"]):
                image = pipe(prompt, negative_prompt=config["negative_prompt"], width=768, height=448,
                    num_inference_steps=20, generator=torch.Generator(device=device).manual_seed(config["seed"] + index)).images[0]
                path = output / f"validation_{index:02d}.png"
                image.save(path)
                paths.append(str(path))
        contact_sheet(paths, output / "validation.png")
        mlflow.log_artifact(str(output / "validation.png"))
        mlflow.log_artifacts(str(lora_path), artifact_path="lora")
        result.update({"status": stop_reason, "step": step, "checkpoint": str(checkpoint),
                       "start_step": start_step, "steps_this_run": step - start_step,
                       "training_elapsed_seconds": elapsed_training, "max_run_seconds": config["max_run_seconds"],
                       "resume_checkpoint": resume,
                       "lora_path": str(lora_path), "base_model_revision": revision,
                       "reviewed_data": dataset.reviewed, "run_id": mlflow.active_run().info.run_id})
        atomic_json(output / "result.json", result)
        mlflow.log_artifact(str(output / "result.json"))
        return result
