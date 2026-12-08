# Final trained style-transfer models

Private local artifacts for the two completed **image baseline** tracks. The demo
loads these files without contacting Databricks or Hugging Face. Video inference
applies the same image model independently to each sampled frame. Temporal model
development remains deferred.

The downloaded/exported package occupies approximately **6.24 GB** (decimal).
The inference files require approximately **5.75 GB** if the optional original
training checkpoint is left behind. Python environments and generated videos
are additional disk usage.

| Main weight artifact | Exact bytes | Decimal size |
|---|---:|---:|
| CycleGAN inference generator | 45,517,364 | 45.52 MB |
| CycleGAN original training checkpoint | 495,135,383 | 495.14 MB |
| Diffusion Counterfeit base | 5,672,794,774 | 5.673 GB |
| Final trained LoRA | 25,548,064 | 25.55 MB |

Configuration, tokenizer, model cards and requirements add approximately 1.6 MB.
See `manifest.json` for the complete byte counts and checksums.

| Directory / file | Purpose |
|---|---|
| `cyclegan/generator.safetensors` | Final real-soccer → anime ResNet-9 generator, exported without changing its tensors. This is all the learned CycleGAN state needed for inference. |
| `cyclegan/config.json` | Architecture revision, source checkpoint, run ID and training step. |
| `cyclegan/training_checkpoint.pt` | Original complete training checkpoint: both generators, discriminators, optimizers and RNG state. Retained for provenance/resume; the app never unpickles it. |
| `diffusion/lora/pytorch_lora_weights.safetensors` | Final rank-32 style adapter at update 3,000. |
| `diffusion/lora/base_model.json` | Exact base/config repository revisions used for training. |
| `diffusion/base/Counterfeit-V3.0_fp32.safetensors` | Counterfeit-V3.0 SD1.5 base checkpoint. The adapter requires this base. |
| `diffusion/sd15_config/` | Offline tokenizer, architecture, scheduler and licence files, pinned independently of the base checkpoint. These are configuration files, not a second base model. |
| `manifest.json` | Exact byte sizes and SHA-256 hashes for the downloaded/exported artifacts. |
| `validation.json` | Offline MPS image/video tests, export parity, adapter toggling and live app request results. |
| `requirements.txt` | Python 3.11 inference dependencies, retaining the original Diffusers/Transformers/PEFT versions. |

CycleGAN comes from MLflow run `87ec5dfc439c48cabe721c089dd490f4`, update
21,345. LoRA comes from `135e8752bbdb4487bdd51c6b1d232054`, update 3,000.
These are the checkpoints used in the completed action-shot comparisons; “final”
means the last completed training checkpoints, not a new training run or a claim
of production quality. The CycleGAN architecture and MIT licence remain in
`../track_a_cyclegan/vendor/`; Counterfeit's licence is CreativeML Open RAIL-M.

The base uses revision `d8ce63b3eb8e9102e54b3fcc07f9cb7a28ef30fc`;
the SD1.5 configuration uses `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.
The demo uses SD1.5 **img2img plus LoRA**. It does not add untrained ControlNet,
AnimateDiff, motion modules or a different anime checkpoint.

The tensor-only `.safetensors` files are the native inference artifacts for these
models. GGUF conversion and redundant pickle/`.bin` copies are unnecessary for
the PyTorch/Diffusers application. The original `.pt` is preserved separately.

Recreate downloads and export, from the repository root:

```bash
uv venv 4-Model-Ops/demo_app/.venv --python 3.11
uv pip install --python 4-Model-Ops/demo_app/.venv/bin/python \
  -r 4-Model-Ops/demo_app/requirements.txt
4-Model-Ops/demo_app/.venv/bin/python \
  3-Modeling/style-transfer/export_model_artifacts.py --profile KWANG_FEVM
```

If a package mirror lacks `huggingface-hub==0.36.0`, add the official source
release to the install command:
`https://codeload.github.com/huggingface/huggingface_hub/tar.gz/refs/tags/v0.36.0`.
The export uses authenticated Databricks CLI operations and public model
downloads; no token needs to be copied into the source.

Keep the large weight files private and excluded from Git. To move the demo to
another computer, copy this entire directory alongside the repository, install
the demo's requirements, and run `4-Model-Ops/demo_app/app.py`.
