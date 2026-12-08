# Soccer-to-anime training

This project implements shared frame preparation, evaluation baselines, image CycleGAN training,
and SD1.5 style LoRA training for the [project specification](../AGENTS.md). The owner has directed
the pipeline to assume satisfactory environments and use Databricks AI environment version 6.

[WriteUp.md](WriteUp.md) explains the preparation, evaluation, and training methodology,
including current settings, limitations, and the results still to be added.

[EVALUATION.md](EVALUATION.md) assesses the completed checkpoints, identifies the validation
sources and preparation problems, and gives instructions for testing your own images and videos.

[ACTION_SHOTS.md](ACTION_SHOTS.md) documents the owner-selected Part 1 clips, verified local/
Volume transfer, and continuous evaluation across the complete requested timestamp windows.

[PresentationNotes.md](PresentationNotes.md) supplies a slide-generation agent with verified
data, preparation/EDA, architectures, training, baseline comparisons, results, and limitations.
It defers to that agent's assigned presentation style; the owner supplies sample clips separately.

[model_artifacts/README.md](model_artifacts/README.md) describes the downloaded final CycleGAN
and diffusion weights, exact sizes, requirements and checksums. The local
[demo app](../../4-Model-Ops/demo_app/README.md) now runs both trained models on uploaded images
and short video previews, using CUDA, Apple MPS or CPU and entirely local model files.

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
| `notebooks/03_test_cyclegan.py` | Source provenance, checkpoint inference on held-out/custom images, per-frame video, metrics |
| `notebooks/04_test_diffusion.py` | Matched base-vs-LoRA img2img, original prompt comparison, custom images/video, metrics |
| `notebooks/05_evaluate_action_cyclegan.py` | Full Part 1 windows at 12 fps, batched CycleGAN, dense spatial/temporal metrics |
| `notebooks/06_evaluate_action_diffusion.py` | Continuous matched base/LoRA evaluation with batched bf16 autocast |
| `notebooks/07_summarize_action_shots.py` | CPU summary, per-clip metrics, source/CycleGAN/base/LoRA comparison videos |

The former scaffold notebook paths forward to these training notebooks. Parameters are available
as Databricks widgets and local `S2A_` environment variables.

| Parameter | Default | Purpose |
|---|---|---|
| `environment` | Auto from notebook context | `local` or `databricks` data roots |
| `artifact_root` | Runtime-specific project path | Override prepared data and checkpoint destination |
| `run_mode` | `benchmark` | `benchmark` or `train` |
| `resume_checkpoint` | Empty | Full path to a saved `latest.pt` checkpoint |
| `allow_long_run` | `false` | Owner approval for training projected above two hours |
| `max_run_seconds` | Training config value | Per-invocation training budget, excluding setup/final previews |
| `allow_unreviewed_data` | `false` | LoRA: use candidates for full training and log `reviewed_data=false` |

For the saved job, use `cyclegan_resume` and `diffusion_resume` to supply the two checkpoint paths.
Training configurations retain the specified 100+100 CycleGAN epoch schedule and 3,000-step LoRA
target. Benchmark mode stops after 500 optimizer steps. The saved job supplies a 7,200-second
CycleGAN training budget and a 6,000-second LoRA budget; each trainer saves its state when its
budget is reached. Task timeouts are 9,000 and 7,800 seconds to leave room for setup and previews.
Full training measures throughput after 500 new updates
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

Review is a data-quality choice: discard unsuitable images, subtitles/effects, and duplicates;
check character/scene coverage; and correct captions to describe the actual content with the
`s2a_style,` prefix. A successful benchmark establishes execution, not image/caption quality.
The owner can explicitly bypass curation with `allow_unreviewed_data=true` in the notebook/job
or `S2A_ALLOW_UNREVIEWED_DATA=true` locally. Full training then reads `lora_candidates.csv`
without approval/count gates, retains caption-prefix validation, and records `reviewed_data=false`
plus the exact manifest and shot distribution in MLflow. It does not mark candidates approved.

The current candidate manifest contains 171 images: 6 wide, 105 medium, 45 close-up, and 15 crowd
images. Automatic shot labels need review. For a wide-shot application, additional diverse wide
views are more useful than adding close-ups; repeated sampling does not add unique views.

## MLflow and evaluation

### Inspect the completed 500-step pilots

Both training tasks completed successfully in parent run `335793388806823`. The job default
is `run_mode=benchmark`, so 500 updates is the intended stopping point, not the full schedule.

- [CycleGAN MLflow run](https://fevm-kwang-serverless-stable.cloud.databricks.com/ml/experiments/2241965029898188/runs/c25df84059964e70bb8d14bdeee4ec0d?o=7474650239219790):
  open **Artifacts → samples.png** to see translations of 16 held-out soccer frames.
- [Diffusion MLflow run](https://fevm-kwang-serverless-stable.cloud.databricks.com/ml/experiments/2241965029898201/runs/779763ce0dda4312aa7100404c658b21?o=7474650239219790):
  open **Artifacts → validation.png** for four prompt-generated previews and **lora/** for
  exported adapter weights and base-model metadata. These previews do not use soccer inputs.

To view the same grids from a Databricks notebook, without loading either model:

```python
from pathlib import Path
from IPython.display import Image, display

runs = Path("/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/runs")
display(Image(filename=str(runs / "cyclegan/c25df84059964e70bb8d14bdeee4ec0d/samples.png")))
display(Image(filename=str(runs / "diffusion/779763ce0dda4312aa7100404c658b21/validation.png")))
```

For new CycleGAN predictions, restore the `g_ab` generator state from that run's
`checkpoints/latest.pt`; `track_a_cyclegan.train.sample_generator()` writes predictions and a
paired manifest. For diffusion inference, use the exported directory
`runs/diffusion/779763ce0dda4312aa7100404c658b21/checkpoints/step_000500`, which contains adapter
weights and `base_model.json`. Its sibling `latest.pt` is the training-resume checkpoint.
The existing `image_pipeline.build_pipeline()` loads that export with ControlNets, but requires
prepared lineart, depth, and pose maps. The new testing notebooks run a separately labeled
img2img diagnostic without those controls; control-map generation remains later work.

The completed common comparison uses `testA.csv.groupby("clip_id").head(4)` and `testB.csv`
from the prepared snapshot, matching the existing identity/cartoon baseline inputs. The paired
output manifests are passed to `eval.metrics.evaluate_frames()` to report KID/CLIP-KID, pose PCK,
DINO similarity, latency, and input/output grids. Dense 12 fps video previews are also rendered;
dense flow scoring and temporal models remain later work. Dense temporal consistency is still
unmeasured. The current baseline covers 55 frames from 19 usable clips, despite
20 clip IDs in the frozen selection; investigate missing coverage and preserve the selection.

Pilot optimization throughput was 2.0756 updates/sec for CycleGAN and 0.4966 for LoRA.
Those pilots projected 22.7 hours for CycleGAN's 200 epochs and 100.7 minutes for LoRA's
3,000 updates. Actual continuation results appear below. Future training runs need the
appropriate `run_mode=train` and resume parameters. The existing training budget/timeout still
limit each task; `allow_long_run=true` alone does not extend them.

### Resumed training run

[Run 595604166804552](https://fevm-kwang-serverless-stable.cloud.databricks.com/jobs/449476492070857/runs/595604166804552?o=7474650239219790)
ran only the two training tasks, reusing prepared data and completed baselines. Both resumed
their pilot checkpoints at step 500 on separate H100s. CycleGAN stopped at its training budget
after 7,207 seconds and 21,345 total updates (about 25 of 200 epochs). LoRA completed 3,000 total
updates using the existing 171 unreviewed candidates; the continuation took 4,786 seconds.
Checkpoints and final preview grids were saved. MLflow records resume paths, starting steps,
budgets, review status, losses, manifests, and final stopping reasons. Submission details are stored locally
in `artifacts/full_training_run.json`. No automatic repeated CycleGAN continuations are scheduled.

The new [CycleGAN MLflow run](https://fevm-kwang-serverless-stable.cloud.databricks.com/ml/experiments/2241965029898188/runs/87ec5dfc439c48cabe721c089dd490f4?o=7474650239219790)
and [LoRA MLflow run](https://fevm-kwang-serverless-stable.cloud.databricks.com/ml/experiments/2241965029898201/runs/135e8752bbdb4487bdd51c6b1d232054?o=7474650239219790)
both finished. [EVALUATION.md](EVALUATION.md) assesses the results and documents the new
testing notebooks and per-frame video diagnostics.

Evaluation run `1094209467074786` completed successfully on job `161657092157220`. The testing
notebooks default to the completed 21,345-step CycleGAN and 3,000-step LoRA checkpoints. Their
saved job accepts `input_path`, `evaluate`, `strength`, `lora_scale`, `start_s`, and `duration_s`
for custom media, with H100/environment-v6 settings already assigned. Source provenance and
exact usage are in EVALUATION.md. The current checkpoints require data/conditioning improvements;
job success and a lower style distance do not establish acceptable output quality.

### Tracking and implementation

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
