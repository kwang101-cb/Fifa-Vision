# Soccer Broadcast to Sports Anime: Methodology and Training

**Working draft — 2026-12-05.** This document describes the preparation and training
code currently implemented in this project. Configuration values describe intended runs;
measured results should be added from MLflow artifacts after execution. The broader research
plan is in [AGENTS.md](../AGENTS.md), deployment instructions are in [README.md](README.md),
and execution history is in [PROGRESS.md](PROGRESS.md).

## 1. Objective and experimental design

The goal is to translate soccer broadcast imagery into a modern sports-anime appearance while
preserving the scene: player locations, kit colors, the ball, the pitch, and camera framing.
The initial experiments operate on individual images extracted from videos. Temporal modeling
and complete video export are subsequent stages.

We compare two approaches with different training requirements:

| Track | What is learned | Training inputs | Starting point |
|---|---|---|---|
| A: CycleGAN | Translation between soccer and anime image distributions | Unpaired soccer and anime frames | Newly initialized generators and discriminators |
| B: diffusion LoRA | A small style adapter for an existing diffusion model | Anime stills and content captions | A pretrained SD1.5-family anime model |

The diffusion adapter does not use real soccer frames for training. Soccer images will be used
as inputs to controlled image-to-image inference and for evaluation. Neither track uses shot
outcomes, expected goals, player coordinates, or other structured soccer fields as model inputs.

## 2. Data, storage, and execution

The soccer source is the 505 clips in `Raw_Data/preliminary_training`, with timing and match
metadata from `labels.csv`. `Raw_Data/all_event_clips` is excluded. The synchronized anime
collection contains 141 owner-supplied MP4s; only eligible source categories enter preparation.

Databricks storage is under `kwang_serverless_stable_catalog.kwang_fifa_vision`:

| Volume | Purpose |
|---|---|
| `soccer_goal_metadata` | Preliminary-training videos and their metadata, despite the volume's historical name |
| `anime_raw_media` | Original anime videos |
| `style_transfer_artifacts` | Prepared frames, manifests, masks, checkpoints, samples, and metrics |

Sources are read-only. Derived media and weights remain private. Both training notebooks use
the shared `load_data()` contract: local mode reads `Raw_Data` and Databricks mode reads the
Volumes. Paths differ, but returned manifests and their meanings are consistent.

Each training track receives one dedicated H100 80 GB and sees its GPU as `cuda:0`. Local device
selection prefers CUDA, then Apple MPS, then CPU; practical training speed depends on hardware.
The requested runtime is AI environment v6. The current workspace deployment uses Standard
environment v6 with notebook dependency installation because built-in AI-base selection was
rejected by the workspace API.

The saved job follows this dependency graph:

```mermaid
flowchart TD
    P[00_prepare_data: shared image datasets] --> E[00b_evaluate_baselines: identity and cartoon]
    E --> A[01_train_cyclegan: H100 A]
    E --> B[02_train_diffusion: H100 B]
```

Preparation and baseline scoring are separate tasks. The two training tasks then run
concurrently. A successful benchmark indicates that a bounded training segment completed;
model quality and convergence require separate assessment.

## 3. Shared data preparation

### 3.1 Inventory, reproducibility, and reuse

1. Read the soccer labels, exclude shootouts, and resolve paths to the preliminary-training
   clips. Read anime filenames to identify series, source category, and source-video ID.
2. Load preparation settings and fix the random seed to `3407`.
3. Build a dataset fingerprint from the configuration and source filenames/file sizes. Reuse a
   matching completed dataset through `READY.json`. A changed snapshot requires explicit
   regeneration or a separate prepared version.
4. Reserve four complete soccer matches for evaluation. Shots from those matches never enter
   the training manifests. Source categories marked `episode_full` provide anime references;
   clips, trailers, and promotional videos provide training candidates.
5. Check per-video completion records before processing. Matching records reuse existing
   images and labels. Completed soccer scenes from the original pilot can also be adopted
   after checking split assignments, timestamps, frame files, and final scene coverage.

The current anime separation is by source video/category. It still requires episode provenance
review because a short uploaded clip can overlap footage from a reserved full episode.

### 3.2 Soccer frame extraction and cleaning

For each uncached soccer video, preparation copies the source once to local scratch storage.
It detects camera cuts using reduced-resolution frames, ignores scenes shorter than one second,
and samples frames at 1 fps within the remaining scenes. Frames are resized to 960×540.

The usable interval ends at the earlier of eight seconds into the clip or two seconds before
the recorded shot time. This excludes footage near and after the shot that could reveal the
result. The style-transfer models receive pixels; timing metadata only determines which pixels
may be sampled.

Broadcast overlay removal estimates stationary, edge-rich regions near the top and bottom of
each scene. These regions may contain the score, clock, or other graphics. Their masks are saved,
and OpenCV inpainting fills the masked regions for model input. This is a heuristic and needs
visual inspection; it does not guarantee perfect overlay detection.

### 3.3 Anime frame extraction and cleaning

Anime sources are also split at camera cuts and sampled at 1 fps at 960×540. Reference episodes
are processed before training sources so accepted reference images participate in duplicate
rejection for later training images.

| Preparation limit | Current value |
|---|---|
| Training source window | First 180 seconds |
| Training candidates per video | At most 256 frames |
| Reference candidates per video | At most 1,500 frames |
| Reference collection target | 1,000 accepted frames before shot-category exclusions |

Perceptual hashes reject near-identical images, including held animation frames. Duplicate
matching uses a Hamming-distance threshold of four with an exact indexed search. Batched OCR
examines the bottom 20% of remaining candidates and rejects images with detected text. Accepted
images enter the duplicate index in a fixed source order, including when cached work is reused.

Reference filtering stops once its quota is reached. Already-running workers may finish some
bounded extraction work. Early source windows and caps reduce runtime but can bias the sample
toward earlier portions of videos. Explicit episode timestamp exclusions for openings, endings,
and recaps remain a curation task.

### 3.4 Shot classification and distribution matching

A pretrained CLIP ViT-L/14 classifies retained frames from both domains using text descriptions
of six categories: wide pitch views, medium player views, close-ups, crowds, other material,
and abstract/effect shots. CLIP is used for inference; its weights are not trained here.

Frame inventories and initial category histograms are saved. Frames classified as `other` or
`abstract` are excluded from the final training and evaluation datasets. Both training domains
are then resampled toward the same composition:

| Shot category | Target share |
|---|---:|
| Wide | 45% |
| Medium | 35% |
| Close-up | 15% |
| Crowd | 5% |

Matching camera-view distributions reduces the chance that CycleGAN learns a framing difference
instead of appearance. Dataset size is limited by the smaller cleaned training domain and capped
at approximately 6,000 sampled entries per domain. Sampling can repeat existing frames when a
category is scarce; repeated entries do not increase visual diversity. Missing required
categories or insufficient total data cause preparation to stop for review.

### 3.5 Evaluation sets and LoRA candidates

Twenty soccer clips are selected from the reserved matches, aiming for the target mix based on
each clip's most common shot category. Shortfalls are filled from other available held-out clips.
Their sampled frames from approximately seconds two through eight form the soccer evaluation
manifest. Anime references remain separate from the training manifest.

| Manifest | Role |
|---|---|
| `trainA.csv` | Balanced soccer frames for CycleGAN |
| `trainB.csv` | Balanced anime frames for CycleGAN |
| `testA.csv` | Soccer frames from the 20 selected evaluation clips |
| `testB.csv` | Anime reference distribution for style evaluation |

Preparation also selects up to 300 distinct anime training images as LoRA curation candidates.
Their initial captions describe content through shot-category templates, beginning with
`s2a_style,`. They are marked unapproved and accompanied by a contact sheet. These are starter
captions, rather than the planned detailed tagger/VLM captions.

The reference quota is applied before CLIP exclusions, so the final `testB.csv` can contain
fewer than 1,000 images. The current validation requires at least two references, not the full
target; final reporting must record the actual retained count.

### 3.6 Efficiency, progress, and prepared outputs

Eight bounded video workers stage sources and extract frames locally. Eight publishing threads
copy accepted files to the Volume. CLIP classification uses local images, avoiding another
remote read. GPU filtering/classification consumes results in deterministic order. The complete
soccer pass precedes the anime pass.

Each video publishes its accepted PNGs, masks, and scene manifest before receiving a completion
marker. Interrupted or incomplete sources can be regenerated. Local temporary files are removed
after publication.

For each domain, progress is emitted at 25%, 50%, 75%, and 100% of videos, rounding the required
counts upward. Events include elapsed time, throughput, ETA, frame counts, reused/skipped counts,
and p25/p50/p75/p95 timing statistics. Detailed per-video JSONL accompanies those summaries.
Reused videos and quota skips count as processed. The 100% video milestone precedes final
balancing, contact-sheet generation, and dataset completion.

Prepared outputs live in `style_transfer_artifacts/prepared/v1`. They include the four manifests,
full frame inventories, split assignments, histograms, source completion records, LoRA candidates,
and a final `READY.json`. Five sample grids are generated for each dataset partition.

## 4. Baseline evaluation

`00b_evaluate_baselines` evaluates two reference methods: unchanged input images and an OpenCV
cartoon filter combining smoothing with edges. It selects up to four prepared frames per
evaluation clip, producing at most 80 source frames with the default 20 clips.

The common evaluation grid is 960×540. Metrics are reported overall and by shot category:

| Metric | Question it addresses | Preferred direction |
|---|---|---|
| Inception KID | How close is the output image distribution to anime references? | Lower |
| CLIP-feature KID | How close are the distributions in CLIP feature space? | Lower |
| Pose PCK@0.1 | Are detected player keypoints preserved within 10% of input bounding-box size? | Higher |
| DINOv2 patch similarity | Is input scene structure preserved? | Higher |
| Input/output warping errors | How well do consecutive images agree under motion estimated from the input? | Lower, interpreted alongside content preservation |

Pose detections are matched by bounding-box overlap, with missing output detections penalized.
Warping uses bidirectional RAFT flow and an occlusion mask. Both baseline methods share loaded
evaluation models; repeated frame pairs reuse flow-error results across category summaries.
Matching completed baseline snapshots can be reused.

Inception KID uses the folder API in `clean-fid==0.1.35`, with its internal default of 100
subsets. Each subset is capped by the available image counts and the library's 1,000-image
limit. Groups with fewer than two images in either distribution are excluded from that score.

Current temporal measurements use available sparse stills. They are preliminary measurements,
not a completed dense 12 fps video evaluation. The training notebooks currently save qualitative
outputs; comprehensive learned-model metrics still need to be run through this harness.

## 5. Track A: CycleGAN image training

### 5.1 Learning task and networks

CycleGAN learns from unpaired images: a soccer frame does not need a corresponding drawing of
the same scene. One generator translates soccer to anime; a second translates anime to soccer.
Two discriminators distinguish real images from generated images in their respective domains.

The network definitions come from `junyanz/pytorch-CycleGAN-and-pix2pix`, pinned at commit
`2a7afba2895d52556dd5dfe07e8555ef657ced6f`. Their source, license, and hashes are bundled with the
project and verified when loaded. Training imports those files without cloning a repository.
Both generators use nine residual blocks. The discriminators are the upstream basic PatchGAN
architecture. Normal weight initialization and device placement are explicit in our trainer.

Hugging Face can supply optional compatible generator safetensors through
`pretrained_generators` in the CycleGAN configuration. Each selected file is loaded strictly
into the bundled architecture, and its exact Hub commit is recorded. This downloads weights,
not executable model code. With no selected checkpoint, generators retain random initialization;
we do not silently substitute a checkpoint trained for an unrelated translation task.

### 5.2 Training steps

1. Read `trainA.csv` and `trainB.csv`, plus a fixed sample of 16 soccer evaluation frames.
2. Shuffle soccer training entries and pair each with a randomly selected anime frame.
3. Resize to 960×540, take random 360×360 crops, optionally flip horizontally, and normalize
   pixel values to the model's input range.
4. Generate translations in both directions and translate each result back to its source domain.
5. Update the generators using the combined adversarial, cycle-consistency, and identity losses.
6. Update the discriminators using real images and generated images. Pools of 50 generated
   images per domain provide a mixture of recent and older examples to stabilize training.
7. Record losses and learning rate every ten steps. Save the latest checkpoint every 500 steps
   and at epoch boundaries. Retain epoch snapshots and fixed-image sample grids every ten epochs.
8. At the stopping point, generate a final grid from the fixed evaluation images and save the
   sample manifest, checkpoint reference, throughput projection, and run summary.

| Loss | Purpose | Current weighting |
|---|---|---|
| Least-squares adversarial loss | Make translations resemble the destination domain | Both directions contribute |
| L1 cycle-consistency loss | Recover the source image after translating there and back | 10 per direction |
| L1 identity loss | Avoid changing an image already in the destination domain unnecessarily | Effective weight 5 per direction |

### 5.3 Configuration and resume

The image baseline uses batch size one and Adam with initial learning rate `2e-4` and betas
`(0.5, 0.999)`. The full configured schedule is 100 constant-rate epochs followed by 100 decay
epochs. The current loop uses ordinary floating-point training without mixed-precision autocast.

A checkpoint contains both generators, both discriminators, optimizer states, image pools,
epoch/batch position, step count, random-generator states, configuration, and the upstream
network revision. Resume checks revision compatibility and restores the saved training state.
Training losses alone cannot establish that content and style are preserved; sample inspection
and held-out metrics are needed.

## 6. Track B: diffusion style-LoRA training

### 6.1 Training images and pretrained model

The configured starting model is `gsdf/Counterfeit-V3.0`, an SD1.5-family anime checkpoint.
The selected model revision is resolved to an exact commit and logged with model-card license
metadata when resolving a new revision.

Counterfeit is distributed as individual checkpoints rather than a Diffusers component directory.
The selected weight artifact is `Counterfeit-V3.0_fp32.safetensors` at revision
`d8ce63b3eb8e9102e54b3fcc07f9cb7a28ef30fc`. It is loaded with `from_single_file()`. Architecture,
tokenizer, and scheduler configuration files come from
`stable-diffusion-v1-5/stable-diffusion-v1-5` at
`451f4fe16113bff5a5d2269ed5ad43b0592e9a14`; no base weights are fetched from that configuration
repository. Both sources are recorded in the LoRA export metadata and resumable checkpoint,
and reused by the image and AnimateDiff inference helpers. This fixes the earlier directory-loader
failure on the absent `model_index.json` in the Counterfeit repository.

Benchmark mode reads `lora_candidates.csv` and records `reviewed_data=false`. Full training reads
`lora_curated.csv`, requires 150–300 approved images, and requires the `s2a_style,` caption prefix.
Neither mode enforces a close-up percentage. The original 20% cap was a curation heuristic,
not a LoRA requirement, and was removed at the owner's request. Actual category counts and
fractions are logged, along with the selected training manifest. Captions should describe content
so the adapter can associate the trigger with the desired appearance across different subjects.

An optional training shot filter can select particular views without changing evaluation.
The current automatic candidates comprise 6 wide, 105 medium, 45 close-up, and 15 crowd images
(171 total; 26.3% close-ups). Label review and more diverse wide views are useful for a wide-shot
application. A wide-only evaluation should be defined consistently for both methods and reported
as that narrower task; it does not remove a possible mismatch between training and deployment
views. Restricting full training still requires enough approved images after the explicit filter.

### 6.2 Training steps

1. Load the pretrained tokenizer, text encoder, variational autoencoder (VAE), and denoising UNet.
2. Freeze the pretrained model weights. Add trainable rank-32 LoRA adapters to the UNet's
   attention projections. Only those adapter parameters are optimized.
3. Select the closest configured aspect-ratio bucket for each image, resize/crop to fit it, and
   normalize the pixels. Tokenize the associated content caption.
4. Use the frozen VAE to encode the image into a latent representation and the frozen text
   encoder to produce caption embeddings.
5. Draw random Gaussian noise and a diffusion timestep. Add noise to the image latent using
   the model's diffusion schedule.
6. Ask the UNet, conditioned on the caption, to predict the denoising target. Optimize mean
   squared error against the sampled noise, or the velocity target when required by the scheduler.
7. Accumulate gradients across four images before each optimizer update, clip gradients, and
   update the LoRA weights and learning-rate scheduler. Log loss and learning rate each update.
8. Save resumable checkpoints and inference-ready LoRA exports every 500 updates and at the
   stopping point. Generate four fixed-prompt validation images at the end of the invocation,
   save their contact sheet, and log the exported adapter and result summary to MLflow.

| Setting | Current value |
|---|---|
| LoRA rank | 32 |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | `1e-4` |
| Warmup | 100 optimizer updates, then constant learning rate |
| Microbatch / accumulation | 1 image / 4 microbatches per update |
| Full target | 3,000 optimizer updates |
| Buckets, width × height | 768×448, 640×512, 512×512, 512×640, 448×768 |
| Memory measures | Gradient checkpointing; bf16 UNet autocast on CUDA |
| Validation | Four fixed prompts/seeds, 768×448, 20 inference steps |

The base pipeline is loaded in float32; bf16 autocast applies to the CUDA UNet forward pass.
It does not mean every stored weight is converted to bf16. A LoRA optimizer update represents
four image microbatches, so its iteration count is not directly comparable to CycleGAN's.

The resumable checkpoint contains LoRA parameters, optimizer/scheduler state, data position,
random-generator states, configuration, and the exact base-model revision. Separate safetensor
exports and `base_model.json` support inference. The notebook's `HF_TOKEN = "your_token_here"`
placeholder is only filled if access requires it; credentials are excluded from logged configs.

Fixed-prompt validation checks the learned appearance qualitatively. It does not measure
preservation of a particular soccer input. The separate image-inference helper combines the
adapter with pretrained lineart, depth, and pose ControlNets; these controls are not trained
by the LoRA notebook.

## 7. Benchmarks, MLflow, and artifact records

The saved workflow defaults to benchmark mode. Each training track targets 500 optimizer updates,
then saves its state and reports iterations per second, projected remaining training-loop time,
and peak GPU memory at the benchmark point. Each invocation also has a 6,000-second training-loop
budget; the job task timeout is 7,000 seconds. A time-budget stop can occur before 500 updates.

For full training, the 500-update measurement checks the projected duration. If the projection
exceeds two hours without owner authorization, the trainer stops with a resumable checkpoint.
Projections are estimates for the training loop, not complete end-to-end durations including
runtime setup, model downloads, preparation, or final validation generation.

Separate MLflow experiments track `preparation`, `evaluation`, `cyclegan`, and `diffusion` under
the workspace project's `experiments/` directory. The shared tracking code saves YAML configs,
seeds, Python/PyTorch versions, configuration hashes, and prepared-dataset tags where available.
Track-specific records add progress, losses, metrics, model revisions, sample grids, checkpoint
references, and exported LoRA artifacts. Failures produce a saved error artifact.

Volume artifact locations follow this structure:

```text
style_transfer_artifacts/
  prepared/v1/                         # Shared dataset manifests and source caches
  runs/preparation/<run_id>/progress/   # Per-video JSONL and quartile summaries
  runs/evaluation/<run_id>/             # Identity/cartoon images and metrics
  runs/cyclegan/<run_id>/               # Checkpoints, samples, and result.json
  runs/diffusion/<run_id>/              # Checkpoints, adapters, validation, result.json
```

Local execution uses an SQLite MLflow tracking database and local artifact directories. The
same conceptual records are produced, with different storage roots.

## 8. Results to add

No measured results are populated in this draft. Populate the following from the corresponding
MLflow runs and link the dataset fingerprint, actual image counts, checkpoints, and sample grids.

| Method | Style KID | CLIP-KID | Pose PCK | DINO similarity | Warping error | Runtime / peak memory |
|---|---|---|---|---|---|---|
| Identity | Pending | Pending | Pending | Pending | Pending | Pending |
| Cartoon filter | Pending | Pending | Pending | Pending | Pending | Pending |
| CycleGAN image baseline | Pending | Pending | Pending | Pending | Pending | Pending |
| Diffusion with style LoRA and controls | Pending | Pending | Pending | Pending | Pending | Pending |

Record preparation elapsed time, cache-reuse counts, retained anime references, unique versus
resampled training frames, each training benchmark's update count and throughput, and each
run's stopping reason. Compare throughput together with resolution, precision, and effective
batch size. Visual review should examine tiny players, the ball, kit-color drift, and artifacts.

## 9. Scope limits and next experiments

The implemented training paths are image CycleGAN and SD1.5 attention LoRA. ControlNet frame
inference and an AnimateDiff/FreeNoise constructor are present as supporting code. Temporal
CycleGAN training, dense temporal datasets and flow preparation, control-map extraction, full
video inference/export, parameter sweeps, optional CUT/Wan experiments, and the unified final
comparison remain later work. Configuration entries for those phases do not establish that
their training or evaluation has run.

Before final claims, review anime episode provenance and exclusions, inspect automatic labels
and overlay masks, finish LoRA image/caption curation, enforce/report the reference-set target,
and evaluate learned outputs with the shared harness. Sparse still sampling and source-window
caps limit temporal and coverage claims. The soccer sample comes from a small, selected set of
FIFA-uploaded matches, so results should not be generalized to all broadcasts without further
testing. Current per-frame models also have no learned temporal-consistency objective.

## 10. Implementation references

- [Preparation configuration](configs/preparation.yaml), [orchestration](data_prep/ingest.py),
  [extraction and reuse](data_prep/extraction.py), and [progress logging](data_prep/progress.py).
- [CycleGAN configuration](configs/cyclegan.yaml) and [training loop](track_a_cyclegan/train.py).
- [Diffusion configuration](configs/diffusion.yaml) and [LoRA training loop](track_b_diffusers/lora/train.py).
- [Evaluation harness](eval/metrics.py), [shared runtime](s2a/runtime.py), and [saved job graph](jobs/training.json).
- External model/code sources: [upstream CycleGAN](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)
  and [Counterfeit-V3.0 model card](https://huggingface.co/gsdf/Counterfeit-V3.0).
