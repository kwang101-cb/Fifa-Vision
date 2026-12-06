# Soccer-to-anime training

This project implements shared frame preparation, evaluation baselines, image CycleGAN training,
and SD1.5 style LoRA training for the [project specification](../AGENTS.md). The owner has directed
the pipeline to assume satisfactory environments and use Databricks AI environment version 6.

[WriteUp.md](WriteUp.md) explains the preparation, evaluation, and training methodology,
including current settings, limitations, and the results still to be added.

Track A uses one H100 80 GB. Track B uses a second H100 80 GB. Preparation and baseline evaluation
are separate tasks on one H100, then the two training tasks run concurrently in separate runtimes.

## Run in Databricks

Deploy from the repository root with the selected profile.

```bash
python -B 3-Modeling/style-transfer/deploy_training.py --profile KWANG_FEVM
```

Add `--run` to start the pipeline's 500-step pilot benchmarks after deployment. Each submission
key identifies one run. Supply a fresh `--submission-key` when intentionally starting a new run.

```bash
python -B 3-Modeling/style-transfer/deploy_training.py --profile KWANG_FEVM \
  --run --submission-key soccer2anime-pilot-v1
```

Deployment uploads source modules and notebooks to
`/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer`, creates the output volume, and
creates or updates the saved **FIFA Vision - Style Transfer Training** job. The local
`artifacts/deployment.json` records the job ID, selected runtime, and run ID when submitted.

`jobs/training.json` selects `databricks_ai_v6` and `GPU_1xH100` for each task. Where the workspace
rejects the built-in AI base environment preview, deployment uses Standard environment version 6
and records that choice. The notebook dependency cells supply the required packages in that case.
GPU tasks ignore the job's performance target.

The current workspace deployment selected Standard v6 because its API rejected built-in AI
base-environment selection. The saved job ID is `449476492070857`.

## Notebooks

| Notebook | Execution |
|---|---|
| `notebooks/00_prepare_data.py` | Parallel frame preparation, overlay masks, anime filtering, CLIP balancing, fixed splits |
| `notebooks/00b_evaluate_baselines.py` | Identity/cartoon baseline metrics, reused for a matching prepared dataset |
| `notebooks/01_train_cyclegan.py` | ResNet-9 generators, PatchGAN discriminators, cycle/identity losses, image pools, checkpoint resume |
| `notebooks/02_train_diffusion.py` | SD1.5 UNet LoRA, content captions, aspect buckets, gradient accumulation, checkpoint resume |

The former scaffold notebook paths forward to these training notebooks. Parameters are available
as Databricks widgets and local `S2A_` environment variables.

| Parameter | Default | Purpose |
|---|---|---|
| `environment` | Auto from notebook context | `local` or `databricks` data roots |
| `artifact_root` | Runtime-specific project path | Override prepared data and checkpoint destination |
| `run_mode` | `benchmark` | `benchmark` or `train` |
| `resume_checkpoint` | Empty | Full path to a saved `latest.pt` checkpoint |
| `allow_long_run` | `false` | Owner approval for training projected above two hours |

For the saved job, use `cyclegan_resume` and `diffusion_resume` to supply the two checkpoint paths.
Training configurations retain the specified 100+100 CycleGAN epoch schedule and 3,000-step LoRA
target. Benchmark mode stops after 500 optimizer steps. Each task also has a 6,000-second training
budget and saves its state on reaching that budget. Full training measures throughput at step 500
and pauses with a checkpoint when projected duration exceeds two hours and `allow_long_run=false`.

The diffusion notebook declares `HF_TOKEN = "your_token_here"` at the top. Public downloads use
anonymous access. A token explicitly entered in that cell is passed to Hugging Face loaders and
kept out of the logged configuration.

## Data contract and storage

Both training notebooks call the same `load_data()` function from `s2a/runtime.py`. It returns a
`ProjectData` object with real/anime DataFrames and prepared/artifact paths. Locally, sources come
from `<repo>/Raw_Data`, configurable with `S2A_LOCAL_RAW_ROOT`. Databricks sources come from UC
volumes under `kwang_serverless_stable_catalog.kwang_fifa_vision`.

| Volume | Contents |
|---|---|
| `soccer_goal_metadata` | 505 preliminary-training MP4s, labels, freeze-frame JSON, timing metadata |
| `anime_raw_media` | 141 completed anime MP4s |
| `style_transfer_artifacts` | Prepared PNGs, CSV manifests, frozen splits, checkpoints, samples, results |

Training datasets read pixels from image paths. Structured shot fields support manifests and
evaluation. Shootout attempts are excluded. Soccer frame extraction stops two seconds before the
recorded shot time. The source data directories are read-only inputs.

`set_device()` selects `cuda:0` in each Databricks runtime. Locally it selects CUDA, MPS, or CPU.
For two GPUs on a shared local host, set a distinct `CUDA_VISIBLE_DEVICES` for each process.

Prepared artifacts live at `style_transfer_artifacts/prepared/v1`. The preparation task saves
`trainA.csv`, `trainB.csv`, `testA.csv`, `testB.csv`, scene manifests, masks, histograms, and a
`READY.json` fingerprint. Matching snapshots are reused on retries. Use a new prepared version
or explicit `force=true` when changing the source set or preparation configuration.

Preparation uses eight bounded video workers and eight publishing threads. Each source is copied
once to local temporary storage; scene detection scans reduced frames, and still extraction reads
sequentially at 1 fps. PNGs and CLIP inputs stay local until accepted frames are published. Anime
OCR runs in batches of 16, and an exact Hamming-distance index replaces linear perceptual-hash
searches. Training anime is capped at 256 candidate frames / 180 seconds per video; references
at 1,500 candidate frames per video, with OCR stopping once 1,000 references have been accepted.
These limits and worker counts are configurable in `configs/preparation.yaml`.

For each domain, the notebook prints JSON progress at **25%, 50%, 75%, and 100% of videos**.
Counts round up when the number of videos is not divisible by four. Each event includes elapsed
time, throughput, ETA, frame/reuse counts, and p25/p50/p75/p95 video timing statistics for staging,
scene detection, decoding, image processing, filtering, classification, and publishing. Detailed
per-video JSONL and quartile JSON snapshots are saved under
`style_transfer_artifacts/runs/preparation/<mlflow_run_id>/progress/` and logged to MLflow at each
milestone. Timing stages overlap across workers; their sums are not wall-clock duration.

`prepared/v1/source_cache/{real,anime}/<clip_id>.json` is written only after accepted frames and
masks have been published. Retries reuse those source commits, including shot labels and anime
hashes, in deterministic source order. Missing files invalidate the affected source. Completed
soccer scenes from the original pilot can also be adopted after checking their split, timestamps,
file presence, and final scene coverage. Partially written videos are regenerated. Baseline
evaluation has its own task and snapshot cache; overall/per-shot-type metrics reuse pairwise
flow results, and both baseline methods share loaded evaluation models.

Pilot anime references come from full-episode sources. Training uses clip and trailer/PV sources,
with OCR, perceptual deduplication, and CLIP effect-shot filtering. Source-video groups require
episode provenance review before final evaluation claims because separately uploaded videos can
contain scenes from the same episode.

## LoRA curation

Preparation writes `lora_candidates.csv` and a contact sheet. Pilot benchmarks train on those
filtered candidates and log `reviewed_data=false`. For the full run, copy the candidate manifest
to `lora_curated.csv`, edit the content captions, and mark 150–300 selected rows `approved=true`.
The full training loader requires the `s2a_style` caption prefix. There is no close-up cap or
quota in either benchmark or full training; actual shot counts and the close-up fraction are
logged to MLflow. An optional `style_lora.training_shot_types` list (for example `[wide, medium]`)
filters training images only. The notebook also accepts a comma-separated `training_shot_types`
widget/local variable override. The held-out evaluation set remains unchanged.

The current candidate manifest contains 171 images: 6 wide, 105 medium, 45 close-up, and 15 crowd
images. Automatic shot labels need review. For a wide-shot application, additional diverse wide
views are more useful than adding close-ups; repeated sampling does not add unique views.

## MLflow and evaluation

Databricks experiments are under the project's `experiments/` folder with separate experiments
for preparation, evaluation, CycleGAN, and diffusion. Every run logs its YAML configuration,
seed, framework versions, losses, throughput, projected duration, sample grids, and checkpoint
references. LoRA weights are also logged as MLflow artifacts. Local runs use an SQLite tracking
database inside the local artifact directory.

CycleGAN bundles upstream network definitions, their license, commit, and source hashes under
`track_a_cyclegan/vendor`. Each run verifies and logs that provenance. Training imports those
files directly, with no Git clone or remote Python code loading.

CycleGAN can optionally initialize either generator from compatible Hugging Face safetensors
using `configs/cyclegan.yaml`:

```yaml
pretrained_generators:
  g_ab:
    repo_id: owner/compatible-model  # Replace with a real, compatible checkpoint repository.
    filename: generator.safetensors
    revision: main
```

`g_ab` means soccer-to-anime and `g_ba` means anime-to-soccer. File keys/shapes must match the
bundled ResNet-9 architecture exactly. The Hub revision is pinned and recorded. Empty sources
keep the original random-initialization experiment; an unrelated pretrained translation model
is not selected automatically. The CycleGAN notebook declares the same optional `HF_TOKEN`
placeholder as diffusion. Private project weights are not uploaded to any public Hub.

LoRA resolves its base-model revision to a commit and records the model license metadata. The
initial anime checkpoint is `gsdf/Counterfeit-V3.0`, configurable in `configs/diffusion.yaml`.
That repository distributes single checkpoint files rather than a Diffusers directory. The
loader uses the pinned `Counterfeit-V3.0_fp32.safetensors` with `from_single_file()`, and fetches
only architecture/tokenizer/scheduler configuration files from a separately pinned SD1.5
repository. Those configuration files do not replace the Counterfeit weights. Format, filename,
both repository revisions, and license metadata are saved in `base_model.json` beside the LoRA
export and in resume checkpoints. The image/AnimateDiff helpers use that same format-aware
loader. Standard Diffusers directory models remain supported through `from_pretrained()`.

`eval/metrics.py` implements KID, CLIP-feature KID, DINOv2 patch similarity, pose PCK@0.1, and
input/output warping errors. Metrics use 960×540 frames and are reported overall and by shot type.
Warping uses the input's bidirectional RAFT flow with occlusion masking. Identity and cartoon
baselines run before the training branches.

ControlNet image inference and the AnimateDiff pipeline constructor live under
`track_b_diffusers/`. The image helper accepts prepared lineart, depth, and pose control maps.
Temporal CycleGAN training, control-map preparation and sweeps, full video export, Wan, and the
final report remain later phases.

## Local execution

Install `requirements.txt` in the selected local environment, then run the same notebook sources.
Training runs locally only when these scripts are explicitly invoked by the owner.

```bash
python 3-Modeling/style-transfer/notebooks/00_prepare_data.py
S2A_RUN_MODE=benchmark python 3-Modeling/style-transfer/notebooks/01_train_cyclegan.py
S2A_RUN_MODE=benchmark python 3-Modeling/style-transfer/notebooks/02_train_diffusion.py
```

## Anime upload ledger

`sync_anime_uploads.py --profile KWANG_FEVM` resumes completed media uploads. The local
[status](uploads/UPLOAD_STATUS.md) and [JSON ledger](uploads/anime_upload_ledger.json) record
verified byte counts, local SHA-256 hashes, upload attempts, and pending downloads.
