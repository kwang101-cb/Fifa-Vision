# Soccer-to-anime style transfer

We compare two ways to give soccer broadcasts a sports-anime appearance while
preserving the action: an unpaired **CycleGAN trained from scratch**, and a
pretrained **Stable Diffusion 1.5 anime model adapted with LoRA**. The experiment
shows a tradeoff between anime appearance and content preservation; neither
checkpoint reliably preserves all players, the ball and pitch geometry.

## Try the final models

Run the [demo app](../../4-Model-Ops/demo_app/README.md), open **2 · Soccer → anime**,
and upload an image. Select **CycleGAN · final trained generator** or
**Diffusion · final trained LoRA**. The base-model option disables the adapter for
comparison. CUDA, Apple MPS and CPU are selected automatically.

The two trained weight files are included under [model_artifacts](model_artifacts/README.md):

| File | What it contains | Size |
|---|---|---:|
| `cyclegan/generator.safetensors` | Final real→anime generator at update 21,345 | 45.52 MB |
| `diffusion/lora/pytorch_lora_weights.safetensors` | Final rank-32 UNet adapter at update 3,000 | 25.55 MB |

These are inference weights. Intermediate updates, activations, discriminator
weights and optimizer state are not part of these files. The adapter requires
its original pretrained base; it is not a complete diffusion model.

### Download the diffusion base once

After installing the demo's requirements, run from the repository root:

```bash
4-Model-Ops/demo_app/.venv/bin/python \
  3-Modeling/style-transfer/export_model_artifacts.py --base-only
```

This downloads the public **5.673 GB Counterfeit-V3.0 fp32 checkpoint** to
`model_artifacts/diffusion/base/`. No Databricks account or Hugging Face token is
required. The loader uses `from_single_file()` with the included SD1.5 configs.
Base revision: `d8ce63b3eb8e9102e54b3fcc07f9cb7a28ef30fc`; configuration revision:
`451f4fe16113bff5a5d2269ed5ad43b0592e9a14`. Both are recorded in
`model_artifacts/diffusion/lora/base_model.json`.

Once downloaded, inference uses local files. The tested MPS laptop took about
one second per CycleGAN image and 18 seconds per diffusion image at the default
30-step/strength-0.5 setting, excluding loading. These are local timings, not H100
benchmark results.

## Data and preparation

| Collection | Source material | Actual prepared use |
|---|---|---|
| Soccer | 505 preliminary-training broadcast clips, World Cups 2018/2022 | CycleGAN real domain and held-out inputs |
| Anime | 141 source videos: 53 Ao Ashi and 88 Blue Lock | CycleGAN target domain, LoRA stills and style references |
| Action diagnostics | 35 selected FIFA/FOX highlight windows, 234 seconds | Additional evaluation only |

Preparation follows these steps:

1. Resolve source paths, exclude shootouts and hold out four soccer matches.
   Original soccer extraction ends at second 8, before the shot at second 10.
2. Detect camera cuts, discard short transition scenes and extract stills at
   approximately 1 fps on a 960×540 grid.
3. Detect static broadcast graphics, inpaint them for model inputs and retain
   masks for restoring the original overlays in video exports.
4. Filter anime frames with subtitle OCR, perceptual-hash deduplication and CLIP
   relevance/camera-view labels. Full episodes supply reference images; eligible
   short sources supply training stills.
5. Resample the unpaired CycleGAN domains to a common view mix: approximately
   45% wide, 35% medium, 15% close-up and 5% crowd. Prepare distinct captioned LoRA
   candidates separately; LoRA training imposes no close-up cap or quota.

The resulting CycleGAN release has **848 sampled entries per domain**, representing
**448 unique real images and 472 unique anime images**. LoRA uses **171 distinct
anime candidates**, with template captions beginning `s2a_style`. These candidates
were used without manual curation, recorded as `reviewed_data=false`. The anime
reference pool has **467 images**. The frozen soccer selection has 20 clips,
with usable test frames surviving from 19.

### What the data audit found

All 382 sampled wide anime entries came from just **six unique, unsuitable
images**, including grass/shoe detail, empty pitch, beach aerials, credits and
ball/sky. Resampling amplified incorrect labels rather than adding useful wide
match coverage. Subtitles/logos also survived filtering, and only four reference
images were labeled wide. Anime source-video separation does not guarantee
complete episode/event independence across separately uploaded material.

These defects, generic captions and repeated image exposure limit both models.
Repairing relevance, labels, graphics removal and diversity is a stronger next
experiment than simply extending training on the same data.

## Models and training

| | CycleGAN | Diffusion + LoRA |
|---|---|---|
| Starting point | Random initialization | `gsdf/Counterfeit-V3.0`, SD1.5 anime fine-tune |
| Architecture | Two ResNet-9 generators and two 70×70 PatchGAN discriminators | Frozen VAE/text encoder/base UNet; rank-32 attention adapters |
| Training input | Unpaired real and anime images | Captioned anime stills; real images enter only during img2img inference |
| Objective | Least-squares adversarial, cycle-consistency and identity losses | Noise-prediction denoising objective |
| Training controls | Adam 2e-4; cycle weights 10; identity coefficient 0.5; 50-image replay pools | AdamW 1e-4; accumulation 4; 100-step warmup; gradient checkpointing and bf16 autocast |
| Geometry | 960×540 resize, random 360×360 crops, flips | Aspect-ratio buckets, including 768×448 |
| Completed training | 21,345 updates, about 25.2/200 configured epochs | 3,000 optimizer updates |

Both tracks began with 500-step timing pilots. The authorized CycleGAN continuation
ran 20,845 more updates in 7,207 seconds and stopped at its 120-minute budget. LoRA
ran its final 2,500 updates in 4,786 seconds and reached the update target. Training
used **one H100 80 GB per track**, concurrently, on Databricks Standard environment
version 6. MLflow records configurations, seeds, revisions, losses, throughput,
checkpoints and evaluation outputs.

CycleGAN's pinned architecture and MIT license are bundled under
`track_a_cyclegan/vendor/`; training does not clone a repository. The Counterfeit
base uses CreativeML Open RAIL-M. Evaluated diffusion is ordinary img2img plus the
trained adapter. ControlNet, AnimateDiff and temporal CycleGAN are not part of
these results; constructor code for possible extensions remains experimental.

## Evaluation and results

We measure anime appearance with **KID/CLIP-KID** (lower), content preservation
with **pose PCK@0.1 and DINOv2 similarity** (higher), and motion consistency with
**masked warping error using the input's RAFT flow** (lower). Identity and a
bilateral/edge cartoon filter provide sanity-check baselines. Paired images and
videos reveal changes that a distribution score alone can miss.

### Held-out comparison: 55 frames from 19 clips

All methods use the same inputs and 467 anime references. Diffusion uses strength
0.5, 30 requested steps, guidance 7.5 and matched seeds; the trained adapter has
scale 1. Full values are saved in [results/heldout_metrics.csv](results/heldout_metrics.csv).

| Method | KID ↓ | CLIP-KID ↓ | Pose PCK ↑ | DINO ↑ | Sparse warping ↓ |
|---|---:|---:|---:|---:|---:|
| Identity | 0.1464 | 0.0024 | 1.0000 | 1.0000 | 0.0514 |
| Cartoon filter | 0.1595 | 0.0022 | 0.5788 | 0.7232 | 0.0922 |
| CycleGAN | 0.1226 | 0.0020 | 0.6739 | 0.8244 | 0.0717 |
| Diffusion base | 0.1073 | 0.0019 | 0.3462 | 0.6320 | 0.1318 |
| Diffusion + LoRA | 0.0885 | 0.0016 | 0.2989 | 0.6060 | 0.1365 |

CycleGAN preserves more measured structure but stays largely photographic, with
green casts and patchy pitch textures. LoRA improves anime-distribution similarity
while degrading measured content in this benchmark. Diffusion changes players,
faces, kits, lettering, the ball and pitch geometry. Small samples, mismatched
reference framing and undefined pose scores on some wide frames limit conclusions;
small KID gaps are not backed by confidence intervals.

### Continuous action-clip diagnostic

All 35 requested windows were processed at 12 unique fps with 24 fps repeated
playback. One contained duplicate is retained for viewing but excluded from the
aggregate: **34 windows, 2,772 frames and 2,662 within-scene motion pairs**. These
selected highlights may overlap training events; they supplement the frozen test.
The FOX source title mentions 2026, so its selected events are not assumed to all
come from 2022.

| Method | KID ↓ | CLIP-KID ↓ | Pose PCK ↑ | DINO ↑ | Dense warping ↓ |
|---|---:|---:|---:|---:|---:|
| Identity | 0.1021 | 0.0028 | 1.0000 | 1.0000 | 0.0166 |
| CycleGAN | 0.0979 | 0.0023 | 0.6602 | 0.8849 | 0.0286 |
| Diffusion base | 0.0704 | 0.0019 | 0.2619 | 0.5926 | 0.1361 |
| Diffusion + LoRA | 0.0592 | 0.0014 | 0.2661 | 0.5590 | 0.1444 |

LoRA slightly improves PCK over the base in this diagnostic, while DINO and
warping worsen. The diagnostic uses a full-set unbiased KID estimator and dense,
correlated frames; its scores are not directly comparable with the earlier
subset-based still benchmark. Both tables use the same unchanged checkpoints.

[results/](results/) contains overall scores, per-clip scores, equal-weight clip
means and source URL/time windows. [manual_youtube_clips.md](manual_youtube_clips.md)
is the machine-read source list used by the download utility, not a progress log.

## Images, video and validation sources

The app writes stylized media, side-by-side comparisons and timing/settings JSON
under its ignored `outputs/` directory. Video applies the image model separately
to each frame, restores detected overlays and copies available audio. Temporal
training remains deferred; expect flicker and structural drift. The app defaults
to a two-second preview at four unique fps and accepts windows up to six seconds.

Original CycleGAN training previews translate 16 real test frames, with source
video/timestamp mappings in `samples.csv`. Original diffusion training previews
are four **text-to-image** prompt generations and have no source photograph.
Use the testing notebooks or app for matched image-to-image comparisons.

Saved four-panel action videos are discovered at
`RawData/action_shots/evaluation/part_1/` or `ANIME_RESULTS_DIR`. Source media and
rendered examples are supplied separately from the assignment ZIP.

## Reproduce the pipeline

| Location | Purpose |
|---|---|
| `data_prep/` | Scene splitting, extraction, overlays, anime filtering and balancing |
| `track_a_cyclegan/` | CycleGAN architecture initialization and training |
| `track_b_diffusers/` | Pinned base loading and LoRA training |
| `eval/` | Shared metrics and action-video comparison |
| `s2a/` | Shared local/Databricks data loading, device selection and inference |
| `configs/` | Preparation, training and inference settings |
| `notebooks/` | `00` prepare, `00b` baselines, `01` CycleGAN, `02` LoRA, `03–04` custom inference, `05–07` action evaluation |
| `jobs/` | Databricks training and evaluation task definitions |
| `results/` | Final evaluation tables and action-source provenance |

For local training/notebook execution, install `requirements.txt`, select
`environment=local` (or `S2A_ENVIRONMENT=local`) and use
`Raw_Data/preliminary_training/` plus `Raw_Data/anime/`. Override the raw root with
`S2A_LOCAL_RAW_ROOT`. Both notebooks return the same manifests in local and
Databricks modes. Databricks selects CUDA; local mode selects CUDA/MPS/CPU.

The original Databricks schema is
`kwang_serverless_stable_catalog.kwang_fifa_vision`, with Volumes
`soccer_goal_metadata`, `anime_raw_media` and `style_transfer_artifacts`.
The workspace project is `/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer`.
Only preliminary-training soccer clips are used; `all_event_clips` is excluded.
To deploy sources/job definitions, with authorized workspace access:

```bash
python 3-Modeling/style-transfer/deploy_training.py --profile KWANG_FEVM
```

Deployment alone does not launch training. `--run` explicitly starts a 500-step
pilot. Environment AI v6 is requested where supported, with Standard v6 fallback.
The original checkpoints can optionally be re-exported with
`export_model_artifacts.py --profile KWANG_FEVM`; this downloads training state
for export, which stays ignored and outside the submission. Final training run
IDs are preserved in the included model configurations and checksum manifest.
