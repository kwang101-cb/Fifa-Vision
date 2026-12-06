"""Construct the specified temporal diffusion pipeline from trained style weights."""

import json
from pathlib import Path

from diffusers import AnimateDiffVideoToVideoControlNetPipeline, ControlNetModel, MotionAdapter
import torch
from track_b_diffusers.base_model import load_base_pipeline


def build_pipeline(config: dict, lora_path: str, device, hf_token=False):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    pin = json.loads((Path(lora_path) / "base_model.json").read_text())
    controls = [ControlNetModel.from_pretrained(entry["model"], torch_dtype=dtype, token=hf_token)
                for entry in config["image_pipeline"]["controls"].values()]
    adapter = MotionAdapter.from_pretrained("guoyww/animatediff-motion-adapter-v1-5-3",
                                            torch_dtype=dtype, token=hf_token)
    base = load_base_pipeline(pin, dtype, hf_token)
    pipe = AnimateDiffVideoToVideoControlNetPipeline.from_pipe(
        base, motion_adapter=adapter, controlnet=controls).to(device)
    pipe.load_lora_weights(lora_path)
    pipe.enable_vae_slicing()
    pipe.enable_free_noise(context_length=config["animatediff"]["frames"],
                           context_stride=config["animatediff"]["context_stride"])
    return pipe
