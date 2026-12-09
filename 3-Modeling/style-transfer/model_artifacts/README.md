# Final trained weights

The submission includes exactly two trained weight files:

| File | Contents | Exact bytes |
|---|---|---:|
| `cyclegan/generator.safetensors` | Final real→anime ResNet-9 generator, update 21,345 | 45,517,364 |
| `diffusion/lora/pytorch_lora_weights.safetensors` | Final rank-32 UNet style LoRA, update 3,000 | 25,548,064 |

**Combined trained weights: 71.07 MB.** The generator tensors match the original
CycleGAN checkpoint. Neither file contains intermediate checkpoints, activations,
discriminators or optimizer state. The LoRA contains adapter parameters only.
`manifest.json` records checksums, sizes and the training/base-model provenance.
`requirements.txt` lists inference dependencies.

CycleGAN can run directly with the included bundled architecture. Diffusion also
requires the **5.673 GB Counterfeit-V3.0 base**, which is excluded from Git and the
assignment ZIP. Download it once using `export_model_artifacts.py --base-only`, as
shown in the [project README](../README.md). Its tokenizer/config files and model
cards are retained under `diffusion/`; their pinned revisions are recorded in
`diffusion/lora/base_model.json`.

The original 495.14 MB CycleGAN training checkpoint and local download/test records
remain excluded. See the [demo instructions](../../../4-Model-Ops/demo_app/README.md)
for image and short-video inference. Temporal model development is deferred.
