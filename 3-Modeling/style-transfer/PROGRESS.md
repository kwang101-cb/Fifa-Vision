# Progress ledger

## Project status

Revised [WriteUp.md](WriteUp.md) into a compact methodology narrative explaining the preparation,
CycleGAN and diffusion-LoRA choices, why they were made, and the verified execution evidence.
It includes the removal of the close-up cap and the checkpoint-format correction. Detailed
settings remain in configuration files and execution history remains in this ledger. The README
links to the write-up and future deployments include it.

**Current phase:** The bounded CycleGAN continuation and full LoRA update target completed.
Matched-input evaluation, source inspection, and independent-frame video previews are now
implemented. Data-quality failures were found in the pilot's anime selection; see EVALUATION.md.

**Last updated:** 2026-12-08

## Local model artifacts and live demo

Implemented on `model-ops-demo-app`, keeping the original trained checkpoints unchanged.
`model_artifacts/` contains the exact CycleGAN training checkpoint (495,135,383 bytes),
an extracted tensor-identical real→anime generator (45,517,364 bytes), the final rank-32
LoRA (25,548,064 bytes), and the pinned Counterfeit fp32 base (5,672,794,774 bytes).
Together with offline tokenizer/configuration files and requirements this is about 6.24 GB.
`manifest.json` records file sizes and SHA-256 hashes. Large weights remain private and ignored
by Git. `export_model_artifacts.py --profile KWANG_FEVM` recreates the package using the
authenticated CLI and public base downloads, without copying credentials into code.

The latest `4-Model-Ops/demo_app` offers final CycleGAN, final diffusion+LoRA, and the same
diffusion base with the adapter disabled. It accepts images and video windows of up to six
seconds. The default two-second/four-fps preview bounds laptop inference cost; 12 unique fps
gives the existing 24 fps repeated-frame output. Overlay/audio handling reuses the existing
video inference helper. Models load lazily, one family at a time, on CUDA/MPS/CPU; per-request
settings, device, timings, output and comparison paths are saved locally under `outputs/`.
The existing 35 saved diagnostic videos are also found automatically in `RawData/`.

Preserved Diffusers 0.35.2, Transformers 4.56.2 and PEFT 0.17.1. The local mirror lacks
Hugging Face Hub 0.36.0, so installation used its official source release; the app's lock file
records this reproducibly. Offline validation also identified that Diffusers requires an
explicit adapter `weight_name`; the local loader supplies it and uses `local_files_only=True`.
Both image models and one-second videos passed on Apple MPS with Hugging Face offline flags.
Every extracted CycleGAN tensor matches the original training checkpoint. LoRA changes the
output, and disabling it restores a pixel-identical base prediction with the same seed.
Nine regression tests passed. Real requests through the running Gradio app completed at the
default settings: CycleGAN ~0.9 seconds and LoRA ~17.7 seconds per image, plus initial loading.
The app is bound privately to `http://127.0.0.1:7860` with sharing disabled.

No retraining, new benchmark claims or temporal model work was introduced. The existing
independent-frame limitations and data-quality findings continue to apply.

## Presentation handoff and deferred temporal work

Created [PresentationNotes.md](PresentationNotes.md) as a factual slide-generation handoff:
source/prepared data counts, transformations and EDA findings, baseline architectures, training
techniques/budgets, initial identity/cartoon evaluation, matched-input model results, and the
additional action diagnostic. It preserves the deck agent's own style instructions and leaves
sample clips to the presenter. Prepared counts were checked against the actual saved CSVs and
balanced histograms. README and deployment include the handoff.

The owner explicitly deferred temporal model development. Current video diagnostics apply the
saved image checkpoints frame by frame; no temporal training or new model experiment was launched.

## Part 1 action-shot diagnostic — executing

Downloaded all 35 owner-selected windows from three official FIFA/FOX sources in
`manual_youtube_clips.md`: 234 seconds, 289,071,405 uploaded MP4 bytes, with matching remote
sizes. Local clips and provenance are in `RawData/action_shots`; the verified transfer ledger
is `uploads/action_shots_part1_ledger.json`. Volume inputs are under
`style_transfer_artifacts/user_inputs/action_shots/part_1/`. Only requested windows were uploaded;
full source downloads remain local. The FOX source identifies itself as 2026 and is retained as
selected. A contained three-second duplicate remains available but is excluded from aggregates.

Job `793870603847452`, run `287737964782169`, evaluates full windows on two H100s in environment
v6: CycleGAN task `610194980308868` and base/LoRA diffusion task `391323423809757`. CPU summary
`623342552933471` follows both. Expected coverage is 2,808 sampled frames per method, with 2,772
frames/34 windows scored in aggregate. These are diagnostic clips, not a new frozen benchmark
or goal-prediction dataset; match independence is not certified.

The first attempts exposed an allocator reset before CUDA initialization; reset now follows
model placement in both new and existing custom-media inference. After automatic retries,
per-PNG Volume writes dominated runtime. Canceled those attempts and submitted repair
`1001074086318789`: complete clip caches are reused, and new PNG frames are published losslessly
in `frames.zip` with archive-member paths. Local manifest resolution is shared across tracks.
Forty-six tests cover startup, local/Volume resolution, archive round-trip, batching/seeds,
source-flow reuse, overlaps/cuts, real-video timing, and audio retention. Outcomes remain pending;
[ACTION_SHOTS.md](ACTION_SHOTS.md) documents sources, methods, paths, and execution.

## Completed training and checkpoint evaluation

Training parent `595604166804552` completed successfully:

- CycleGAN task `57504646962663`, MLflow `87ec5dfc439c48cabe721c089dd490f4`, stopped with
  `time_budget_reached` at 21,345 total steps (20,845 new), after 7,207.0 seconds. This is about
  25.2/200 configured epochs. Latest checkpoint and samples are under that run's directory.
- LoRA task `208881032847336`, MLflow `135e8752bbdb4487bdd51c6b1d232054`, stopped with
  `target_steps_complete` at 3,000 total steps (2,500 new), after 4,786.0 seconds. Export:
  `checkpoints/step_003000`. Training retained all 171 candidates and `reviewed_data=false`.

Inspected final previews and all six unique anime images labeled wide. Those six are unsuitable
wide-match examples (including beach aerials, credits, empty pitch, grass/shoe detail, and ball/sky).
They account for 382 sampled CycleGAN entries, revealing heavy repetition and wrong framing
labels. Subtitles/logos also survived filtering. Saved a private visual audit to
`style_transfer_artifacts/reviews/20261206/training_audit.png`; the prepared v1 snapshot is intact.

Added separate `03_test_cyclegan` and `04_test_diffusion` notebooks and shared inference helpers.
They show source provenance, accept images/directories/video, compare input/output pixels,
and log paired manifests, grids, timing, and metrics to MLflow. Video uses independent frames,
12 fps sampling, 24 fps repeated playback, overlay restoration, optional original-audio copying,
and side-by-side MP4s. This does not implement temporal CycleGAN or integrated AnimateDiff.
All 36 regression tests passed, including real video encoding/timing and audio retention.

Deployed evaluation job `161657092157220` and started run `1094209467074786`:

- CycleGAN task `1037229675071927`, testing MLflow experiment `3598074184210190`, run
  `95ab06912eae4807b042cf850ebcf769`.
- Diffusion task `606007599371669`, testing MLflow experiment `3598074184210191`, run
  `181740f0635f43719076bd315dd3a28c`.

Both use the same 55 held-out inputs as the completed baselines. Diffusion uses matched seeds,
prompts, and precision for adapter-disabled versus scale-1 LoRA img2img at strength 0.5. Original
text-only prompt comparisons show collage/kit-sheet layouts and fake branding introduced with
the adapter enabled on those four prompts. Both img2img variants alter players/pitch geometry.
Three-second, 36-frame previews are rendered from `ARG_KSA_011_P2_69`, source seconds 3.1–6.1.
Both evaluation tasks completed `SUCCESS`. Overall results (55 inputs):

| Method | KID | Pose PCK | DINO | Sparse-frame warping |
|---|---:|---:|---:|---:|
| Identity | 0.1464 | 1.0000 | 1.0000 | 0.0514 |
| Cartoon | 0.1595 | 0.5788 | 0.7232 | 0.0922 |
| CycleGAN | 0.1226 | 0.6739 | 0.8244 | 0.0717 |
| Diffusion base | 0.1073 | 0.3462 | 0.6320 | 0.1318 |
| Diffusion + LoRA | 0.0885 | 0.2989 | 0.6060 | 0.1365 |

Lower KID improves distribution matching but does not compensate for moved/missing players,
pitch/kit changes, fake text, or poor temporal behavior. The dense previews contain 72 encoded
frames at 24 fps from 36 unique frames. Consecutive-frame inspection shows severe CycleGAN
pitch patches and unstable diffusion player details. Wide-view PCK remains undefined because
there are no detected source keypoints. Full results and a checkpoint timeline (base/500/3,000)
are saved under `style_transfer_artifacts/reviews/20261206/`. The original 500-step wide prompt
shows a stadium scene; the 3,000-step version becomes a collage, supporting checkpoint selection
and data repair ahead of further LoRA updates.

Recommendations: repair data in a new release before extra training; mine existing uploaded
action footage, review labels/graphics/captions, compare earlier saved LoRA exports, and add
the planned geometry/temporal conditioning. No further training was submitted. Full findings,
scores, media paths, and custom-test instructions are in [EVALUATION.md](EVALUATION.md).

## Historical launch observations

## Resumed training on the current datasets

The owner requested training immediately, a 120-minute CycleGAN budget, and using the current
LoRA data without mandatory review. Added an explicit `allow_unreviewed_data=true` option for
full LoRA training. It selects `lora_candidates.csv` and logs `reviewed_data=false`; it never
marks unreviewed rows approved. The curated path and caption-prefix validation remain available.
There is no close-up quota. All 29 regression tests passed, including the explicit override and
preservation of review status.

Submitted parent run `595604166804552` on saved job `449476492070857` using `KWANG_FEVM`:

- `train_cyclegan`: task `57504646962663`, resuming pilot run
  `c25df84059964e70bb8d14bdeee4ec0d/checkpoints/latest.pt` at step 500, with a 7,200-second
  training budget and 9,000-second task timeout for setup/checkpointing/previews.
- `train_diffusion`: task `208881032847336`, resuming pilot run
  `779763ce0dda4312aa7100404c658b21/checkpoints/latest.pt` at step 500, targeting 3,000 total
  updates on 171 current candidates. Training budget is 6,000 seconds, task timeout 7,800
  seconds; expected remaining optimization is approximately 84 minutes.
- `prepare_data` and `evaluate_baselines` are skipped by the partial-run selection. Existing
  prepared data and successful baseline outputs are reused without restarting their notebooks.

Verified optimization beyond the resumed checkpoint: CycleGAN MLflow run
`87ec5dfc439c48cabe721c089dd490f4` reached step 550 with `start_step=500` and a 7,200-second
budget. Diffusion MLflow run `135e8752bbdb4487bdd51c6b1d232054` reached step 504 with
`start_step=500`, `target_steps=3000`, `training_images=171`, and `reviewed_data=False`.
Its base loaded in 11.764 seconds. Both tasks are `RUNNING`; final results remain pending.
Checkpoints continue
every 500 updates, with final grids and result JSON. MLflow logs starting steps, resume paths,
budgets, manifests, review status, losses, and final elapsed time/stopping reason. The local
`artifacts/full_training_run.json` records the exact submission. The CycleGAN authorization covers
this bounded segment; no automatic reruns or full 22.7-hour schedule were started.

## Completed pilots and next comparison

Verified parent run `335793388806823` is `SUCCESS`, including preparation, identity/cartoon
baselines, CycleGAN task `755456773060014`, and diffusion task `1101254160101873`. Both trainers
returned `status=benchmark_complete`, `step=500`; the job's `run_mode=benchmark` caused the stop.

| Track | MLflow run | Optimizer updates/sec | Projected configured schedule |
|---|---|---|---|
| CycleGAN | `c25df84059964e70bb8d14bdeee4ec0d` | 2.0756 | 81,711.7 seconds / 22.7 hours for 200 epochs |
| Diffusion LoRA | `779763ce0dda4312aa7100404c658b21` | 0.4966 | 6,041.1 seconds / 100.7 minutes for 3,000 total updates |

Diffusion has about 83.9 minutes of optimization remaining from step 500 at the measured rate.
Setup, loading, and final previews add time. Equal step counts do not represent equal work:
LoRA accumulates four image microbatches per optimizer update, while a CycleGAN update trains
both directions and their discriminators.

Artifacts are under
`/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/runs/`:

- `cyclegan/c25df84059964e70bb8d14bdeee4ec0d/`: `samples.png`, `samples.csv`,
  `samples/`, `result.json`, and resumable `checkpoints/latest.pt`.
- `diffusion/779763ce0dda4312aa7100404c658b21/`: `validation.png`, individual previews,
  `result.json`, resumable `checkpoints/latest.pt`, and inference LoRA directory
  `checkpoints/step_000500/`, including `base_model.json`.

MLflow also exposes the contact sheets, configurations, result JSON, and diffusion `lora/`
export. CycleGAN's grid contains actual translations of 16 held-out soccer frames. Diffusion's
grid contains four text-to-image prompt previews, not translations of those inputs. Visual
inspection shows weak CycleGAN stylization/color shifts and occasional character/kit-sheet
diffusion generations; no learned-model metric comparison has run yet.

The prepared snapshot is a pilot, not the full Phase 1 target:

- CycleGAN has 848 sampled entries/domain, with 448 unique soccer and 472 unique anime frames;
  original requirements call for 3,000–6,000 frames/domain.
- Anime references contain 467 frames against a 1,000-frame target, including only four wide
  frames. Episode/source provenance and automatic labels still need review.
- The frozen selection lists 20 soccer clips, but `testA.csv` has 63 frames from 19 clips.
  Determine why one selected clip has no surviving frames before claiming full coverage.
- Completed baselines use the first up to four prepared frames/clip: 55 frames from 19 clips.
  Overall identity/cartoon KID is 0.1464/0.1595; pose PCK is 1.0000/0.5788; DINO similarity is
  1.0000/0.7232. These numbers are baseline references, not scores for either learned model.
  Wide-view pose PCK is undefined because the detector found no usable source keypoints.

Immediate next work: a shared inference/evaluation notebook using the saved checkpoints and
the same baseline inputs; input/output grids; base-vs-LoRA diffusion comparison; then the
planned ControlNet maps and strength/conditioning sweeps. Full CycleGAN training remains a
Phase 3 task; Phase 5 has completed only the initial LoRA benchmark. Temporal CycleGAN,
AnimateDiff experiments, dense-video evaluation/export, optional Wan, and final reporting
remain later work. See README for how to inspect the available artifacts now.

## Diffusion checkpoint-format repair

Diffusion task `1090019407813892` failed before optimization because the selected Counterfeit
repository has no `model_index.json`. The trainer incorrectly treated single-file weights as a
Diffusers directory. Verified the actual repository file list and corrected that loading path.

- Pin `Counterfeit-V3.0_fp32.safetensors` at `d8ce63b3eb8e9102e54b3fcc07f9cb7a28ef30fc`.
- Use `from_single_file()` with local architecture/tokenizer/scheduler configs from the separately
  pinned SD1.5 configuration repository. Counterfeit remains the weight source.
- Share format-aware loading between training and the image/AnimateDiff helpers. Save the format,
  weight filename, and both exact repository revisions in export/resume metadata and MLflow.
- All 26 regression tests passed, covering format routing, separate revision pins, missing layout,
  resume selection, and inference-helper reuse. Pinned filenames/config files were checked against
  public repository metadata.
- Deployed the fix and submitted repair `657545613710090`, rerunning only `train_diffusion`.
  Preparation, baseline evaluation, and CycleGAN remain successful.
- Verified real GPU execution in repaired task `1101254160101873`, MLflow run
  `779763ce0dda4312aa7100404c658b21`: the base loaded in 13.573 seconds and reached optimizer
  step 86 with loss 0.038883 at the observation point. The recorded format is `single_file`,
  the filename is `Counterfeit-V3.0_fp32.safetensors`, and the SD1.5 config commit is pinned as
  above. The 500-step benchmark remains running; these observations establish that loading
  and optimization work, not final model quality.

CycleGAN task `755456773060014` completed 500 steps at 2.0756 iterations/second, projecting
81,711.7 seconds (22.7 hours) for its configured full schedule. MLflow run:
`c25df84059964e70bb8d14bdeee4ec0d`. Its checkpoint and fixed samples are saved under that run's
artifact directory. Full training remains subject to the existing long-run approval gate.

## Training startup update history

Baseline task `499291511397336` completed successfully after the KID fix. The two training
branches then failed at startup: CycleGAN's runtime Git clone returned exit status 128, and the
LoRA candidate manifest exceeded the original hard-coded close-up cap.

- Bundled the upstream CycleGAN network definitions and license at commit
  `2a7afba2895d52556dd5dfe07e8555ef657ced6f`, with verified file hashes. Removed runtime Git
  operations and adapted construction/initialization to the actual pinned upstream API.
- Added optional Hugging Face initialization from compatible generator safetensors, with strict
  key/shape matching and exact Hub revision logging. Default CycleGAN training still starts from
  random weights; no unrelated pretrained checkpoint is selected automatically.
- Removed the close-up cap entirely in both benchmark and full LoRA training per the owner's
  updated instruction. Shot counts, fractions, and the selected training manifest are logged.
  Explicit training shot filters do not modify the held-out evaluation set.
- The candidate manifest has 171 unique entries: 6 wide, 105 medium, 45 close-up, and 15 crowd.
  Its 26.3% close-up share is descriptive, not an enforced training condition. Wide-view coverage
  and automatic labels need review before claiming broad wide-shot performance.

Startup regression tests cover offline network construction/backpropagation, bundled source
integrity, compatible/incompatible Hub weights, unrestricted close-up shares, and training filters.
All 20 tests passed. Python/config/provenance parsing and documentation link checks passed.
Deployed both training updates and requested repair `488612136286550` of parent run
`335793388806823`, rerunning only `train_cyclegan` and `train_diffusion`. The successful
preparation and baseline tasks are preserved. Training results remain pending.

## Baseline KID API repair history

The replacement pilot's preparation task `931742335736606` completed successfully. Baseline
evaluation failed because the `clean-fid==0.1.35` folder API does not accept `num_subsets` or
`max_subset_size`; those parameters belong to its lower-level kernel calculation. Removed both
unsupported arguments and disabled DataParallel for the single-GPU evaluator. The library's
internal sampling caps its subset size at the number of available images.

All 12 regression tests passed, including the complete frame-evaluation path with the actual
pinned `compute_kid` API and kernel calculation. Model construction and feature extraction are
stubbed in that test so no weight download or GPU is required; two-output/three-reference
inputs cover small evaluation groups.

Deployed the corrected evaluation module and requested repair `1076759126172124` of parent run
`335793388806823`, rerunning only `evaluate_baselines` and its dependent training benchmarks.
Completed preparation is preserved. Repaired baseline/training outcomes remain pending.

## Preparation performance revision

The original pilot spent nearly an hour in serial soccer extraction. Artifact listings advanced
through 359/505 soccer clips during investigation; sampled GPU utilization was 0%. The owner
authorized replacing that run with a more efficient preparation pipeline. Cancellation was
confirmed for parent run `319396854557227` before deployment of the replacement.

- Added eight bounded video workers, local source/PNG staging, sequential frame reads, reduced
  scene-detection resolution, and eight concurrent publishing threads. CLIP labels are computed
  from local frames and saved in per-source completion markers.
- Added batched GPU OCR, exact indexed Hamming-radius deduplication, candidate caps during
  extraction, and early reference-quota stopping. Source order remains deterministic so global
  deduplication and retries agree.
- Reuse committed sources on retries. Fully written, leakage-safe soccer scenes from the first
  pilot can be adopted after validating split, timestamps, frame presence, and final coverage.
- Emit progress at 25%, 50%, 75%, and 100% of videos in each domain. MLflow receives frame/reuse
  counts, elapsed time, throughput, ETA, and timing percentiles. Detailed per-video JSONL and
  quartile JSON snapshots are saved in each preparation run's `progress/` directory.
- Split baseline scoring into `00b_evaluate_baselines`; cached metrics are reused for matching
  prepared snapshots. Baseline models are loaded once and per-pair flow results are reused
  between overall and shot-type summaries.
- The job graph is now `prepare_data -> evaluate_baselines -> {train_cyclegan, train_diffusion}`.
  Each training track retains its own H100 and 500-step benchmark limit. Runtime remains v6.

Validation: synthetic-video tests cover frame caps, source commit reuse/invalidation, and legacy
adoption. Additional tests cover bounded concurrency, deterministic ordering, quartile counts,
durable logs, and exact hash-distance behavior. Actual speedup is pending the replacement run.

All 11 regression tests passed, and all 31 Python sources, YAML configurations, and the job
graph parsed successfully. Deployed 39 project files using `KWANG_FEVM` and started replacement
parent run `335793388806823` on saved job `449476492070857`. `prepare_data` task run
`931742335736606` is confirmed `RUNNING`; baseline scoring and the training benchmarks await
their dependencies. The workspace again selected Standard environment v6 after rejecting the
built-in AI base environment. Measured preparation speedup and quartile timings are pending.

## Completed setup

- Created two independent notebook sources: CycleGAN and Diffusers/AnimateDiff.
- Created the managed Unity Catalog volumes
  `kwang_serverless_stable_catalog.kwang_fifa_vision.soccer_goal_metadata` and
  `kwang_serverless_stable_catalog.kwang_fifa_vision.anime_raw_media`.
- Uploaded `labels.csv`, `video_sync.csv`, all 505 freeze-frame JSON files, and all 505 MP4s
  from `Raw_Data/preliminary_training/clips` to `soccer_goal_metadata`. The unrelated
  `Raw_Data/all_event_clips` collection is excluded.
- Completed anime uploads to `anime_raw_media` using the explicitly selected `KWANG_FEVM`
  profile. All 141 clips (5,468,877,445 bytes) have matching local and remote byte counts.
  A second scan queued zero uploads and found zero partial downloads. `uploads/UPLOAD_STATUS.md`
  and `uploads/anime_upload_ledger.json` record verified completions and attempt results.
- Imported the two source-format notebooks and README into
  `/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer`.
- Defined the shared local/Databricks data-loading contract (including resolved clip paths) and
  CUDA-first device selection.
- Updated the hardware plan to two H100 80 GB GPUs, one per track, running concurrently in
  independent single-GPU runtimes with separate MLflow experiments required for future runs.
- Deployed saved job `449476492070857` (**FIFA Vision - Style Transfer Training**) with shared
  preparation/baselines followed by parallel CycleGAN and diffusion training tasks.
- Requested `databricks_ai_v6`. The workspace rejected built-in base environment selection with
  `Only custom base environments ... are currently supported`, so the saved job uses Standard
  environment version 6 and notebook dependency installation. `artifacts/deployment.json`
  records the actual selected environment.
- Added checkpoint resume including optimizer and RNG state, CycleGAN image-pool state, model
  revision pinning, and numerical regression tests for the shared evaluation/data contracts.
- Submitted pilot run `319396854557227`. The most recent job status is `RUNNING` on
  `prepare_and_baselines`; `train_cyclegan` and `train_diffusion` wait for that dependency.
  Each training task is configured for a 500-step benchmark on its own H100.
- Six local code regression tests passed. All Python sources, YAML configurations, and the job
  definition parsed successfully. GPU training metrics and outputs remain pending execution.

## Environment assumption

The owner explicitly requested proceeding with implementation and treating the environments as
satisfactory. The pipeline selects `databricks_ai_v6` and proceeds directly to preparation,
baseline evaluation, and the two training tasks. The historical checklist below is informational.

## Historical Phase 0 verification table

| Check | Result | Notes |
|---|---|---|
| Python version | Pending | Record separately for each GPU runtime. |
| PyTorch version / CUDA build | Pending | Record the H100-compatible build and driver per track. |
| H100 B capability and SD1.5 smoke test | Pending | Run in diffusion notebook and log to MLflow. |
| H100 A capability and CycleGAN forward/backward | Pending | Run in CycleGAN notebook and log to MLflow. |
| `StableDiffusionControlNetImg2ImgPipeline` | Pending | Record exact installed API name/version. |
| `MultiControlNetModel` | Pending | Record exact installed API name/version. |
| `MotionAdapter` | Pending | Record exact installed API name/version. |
| `AnimateDiffVideoToVideoControlNetPipeline` / fallback | Pending | Do not substitute without recording it. |
| AnimateDiff FreeNoise API | Pending | Check `enable_free_noise` or documented equivalent. |
| `WanVideoToVideoPipeline`, `WanVACEPipeline` / successors | Pending | Record exact installed API name/version. |

## Dataset status

- Preliminary training data: `labels.csv`, `video_sync.csv`, `freeze_frames/`, and exactly the
  505 MP4s in `Raw_Data/preliminary_training/clips` belong in `soccer_goal_metadata`.
- `Raw_Data/all_event_clips` is intentionally excluded from this project volume.
- Anime media is synchronized incrementally from completed owner-supplied MP4s in
  `Raw_Data/anime`. See `uploads/UPLOAD_STATUS.md` for the current counts and remaining files.

## Next gate

Inspect the completed pilot previews, then connect both learned checkpoints to shared held-out
inference and the existing evaluation harness. Preserve successful preparation and baselines.
Separate comparison notebooks and per-frame video diagnostics are deployed. The temporal models
and full production video pipeline remain unimplemented. Do not infer video consistency from
sparse stills or text-to-image previews.

The two resumed training tasks completed as recorded above. Any further training should use the
data audit and matched-input results to choose the next experiment; no automatic continuations
are scheduled.

Full LoRA training normally uses 150–300 reviewed stills from `prepared/v1/lora_curated.csv` with
an `approved` column. This owner-authorized run instead uses the unchanged candidates through the
explicit override and remains tagged `reviewed_data=false`. Anime source-video splits need episode
provenance review before reporting final held-out evaluation results.

Temporal CycleGAN training, controlled-video sweeps, Wan, and the final comparison report remain
later phases. The ControlNet image and AnimateDiff pipeline constructors are included for the
diffusion inference stages.
