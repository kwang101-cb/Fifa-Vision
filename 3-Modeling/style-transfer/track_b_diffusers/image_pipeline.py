"""Load trained style LoRA with pretrained SD1.5 visual controls."""

import json
from pathlib import Path

from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline
from PIL import Image
import torch


def build_pipeline(config: dict, lora_path: str, device, hf_token=False):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    pin = json.loads((Path(lora_path) / "base_model.json").read_text())
    controls = [ControlNetModel.from_pretrained(entry["model"], torch_dtype=dtype, token=hf_token)
                for entry in config["image_pipeline"]["controls"].values()]
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(pin["repo_id"],
        revision=pin["revision"], controlnet=controls, torch_dtype=dtype, token=hf_token,
        safety_checker=None, requires_safety_checker=False).to(device)
    pipe.load_lora_weights(lora_path)
    pipe.enable_vae_slicing()
    return pipe


def stylize_frame(pipe, image: Image.Image, lineart: Image.Image, depth: Image.Image,
                  pose: Image.Image, prompt: str, config: dict, seed: int) -> Image.Image:
    width, height = config["image_pipeline"]["resolution"]
    controls = [control.convert("RGB").resize((width, height)) for control in (lineart, depth, pose)]
    return pipe(prompt=prompt, negative_prompt=config["negative_prompt"],
        image=image.convert("RGB").resize((width, height)), control_image=controls,
        strength=config["image_pipeline"]["default_strength"],
        controlnet_conditioning_scale=config["image_pipeline"]["default_scales"],
        num_inference_steps=30, generator=torch.Generator(device=pipe.device).manual_seed(seed)).images[0]
