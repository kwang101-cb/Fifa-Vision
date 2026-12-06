# Progress ledger

## Project status

Revised [WriteUp.md](WriteUp.md) into a compact methodology narrative explaining the preparation,
CycleGAN and diffusion-LoRA choices, why they were made, and the verified execution evidence.
It includes the removal of the close-up cap and the checkpoint-format correction. Detailed
settings remain in configuration files and execution history remains in this ledger. The README
links to the write-up and future deployments include it.

**Current phase:** Training pipeline implemented for image CycleGAN and SD1.5 style LoRA.
Environment readiness is assumed satisfactory per the owner's instruction. AI environment
version 6 is the requested runtime. GPU training results will be recorded after execution.

**Last updated:** 2026-12-05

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

Run the saved training job in `benchmark` mode. Preparation writes frame manifests, sample
grids, and identity/cartoon baseline metrics. The dependent CycleGAN and diffusion tasks each
run up to 500 optimizer steps and write MLflow losses, checkpoints, grids, and throughput.

Full LoRA training uses 150–300 reviewed stills from `prepared/v1/lora_curated.csv` with an
`approved` column. Pilot benchmarks use the automatically filtered caption candidates and are
tagged with `reviewed_data=false`. Anime source-video splits need episode provenance review
before reporting final held-out evaluation results.

Temporal CycleGAN training, controlled-video sweeps, Wan, and the final comparison report remain
later phases. The ControlNet image and AnimateDiff pipeline constructors are included for the
diffusion inference stages.
