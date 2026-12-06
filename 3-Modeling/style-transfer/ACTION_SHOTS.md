# Part 1: manually selected World Cup action shots

The owner authorized the URLs and timestamp windows in
[manual_youtube_clips.md](manual_youtube_clips.md). These form an inference/evaluation dataset;
post-shot replays are kept separate from the goal-prediction training dataset.

## Download and storage

- Local clips: `<repo>/RawData/action_shots/*.mp4` (the requested spelling, separate from `Raw_Data`).
- Local manifest: `RawData/action_shots/manifest.csv`.
- Local transfer log: `RawData/action_shots/transfer_ledger.json`, mirrored at
  `uploads/action_shots_part1_ledger.json` in this project.
- Databricks input directory:
  `/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/user_inputs/action_shots/part_1/`.

All 35 requested windows were downloaded, accurately trimmed with ffmpeg, and uploaded using
`KWANG_FEVM`. Their total requested duration is 234 seconds; uploaded MP4s total 289,071,405
bytes. Every remote byte count matches its local file. The manifest stores local SHA-256 hashes,
dimensions, frame rates, audio presence, exact source bounds/URLs, uploader, and source titles.
The sources are two FIFA Qatar 2022 compilations and the owner-selected FOX Sports 2026
compilation. Full source downloads are cached locally in `.source_cache` and excluded from upload.

The requested `00:37–00:40` interval is contained in `00:37–00:41` from the same source. Both
clips remain available, with overlap metadata. The narrower interval is excluded from aggregate
scores, giving 34 aggregate windows and 231 seconds of non-repeated requested coverage within
the explicitly overlapping source. Other cross-video duplicates/match overlap are not certified.

Run or resume acquisition with:

```bash
python -B 3-Modeling/style-transfer/sync_action_shots.py --profile KWANG_FEVM
```

The script processes Part 1 only, downloads each unique source once, publishes completed clips
as they become ready, and records every transfer. Unchanged local hashes and matching remote
sizes allow uploaded clips to be reused on retries. Only the selected windows and manifests are
uploaded. Raw media is excluded from Git.

## Continuous evaluation

Saved job `793870603847452`, initial run
[287737964782169](https://fevm-kwang-serverless-stable.cloud.databricks.com/jobs/793870603847452/runs/287737964782169?o=7474650239219790),
runs the completed CycleGAN and diffusion checkpoints on separate H100s using environment v6.
It processes the entire duration of every requested window, rather than the old three-second
preview limit. Expected sampling is 2,808 frames per method, or 2,772 after the explicit overlap
exclusion in aggregate statistics. Outputs repeat frames for 24 fps playback of 12 unique fps.

- [05_evaluate_action_cyclegan](https://fevm-kwang-serverless-stable.cloud.databricks.com/?o=7474650239219790#notebook/3598074184210198)
  uses the 21,345-step CycleGAN in float32, with inference batches of eight.
- [06_evaluate_action_diffusion](https://fevm-kwang-serverless-stable.cloud.databricks.com/?o=7474650239219790#notebook/3598074184210199)
  compares the pinned base with its adapter disabled and the 3,000-step LoRA at scale 1,
  strength 0.5, and 30 steps. Batches of four use CUDA bf16 autocast; weights remain loaded
  float32. The same source frames and per-frame seed are used for both variants.
- [07_summarize_action_shots](https://fevm-kwang-serverless-stable.cloud.databricks.com/?o=7474650239219790#notebook/3598074184210200)
  runs on CPU after both tracks, combines scores, and renders a video for every clip:
  **top row: source | CycleGAN; bottom row: diffusion base | LoRA**.

These remain independent-frame image models; continuous execution does not add a temporal
attention module. Scene cuts are detected on the sampled source frames and excluded from
RAFT temporal pairs. Each camera scene gets its own static overlay mask, and original overlays
and available audio are restored in the videos. Raw frames, cleaned inputs, generated frames,
overlay masks, and frame-to-source timestamp manifests are retained for inspection. New results
store the PNGs byte-for-byte in `frames.zip`; manifest paths use `frames.zip::member.png`.
`eval.metrics.read_rgb()` reads these paths, or extract the archive to inspect ordinary PNGs.
Earlier completed caches with individual PNGs remain reusable.

Input clips and reference images are staged on local scratch. Scoring and encoding use local
frames, then bounded concurrent copies publish the completed clip. Per-clip `DONE.json` files
and feature banks allow retries to reuse completed work. Progress is logged per clip and at
25%, 50%, 75%, and 100% of the requested windows, with metrics in separate MLflow experiments.

## Scores and their interpretation

The scorer reports KID/CLIP-KID, pose PCK, DINO similarity, inference timing, RAFT warping errors,
valid-flow coverage, and temporal-pair counts. RAFT is computed once per source pair and reused
across diffusion variants. Unlike the previous sparse-still test, these pairs are consecutive at
12 fps and never cross detected cuts. The reference set remains the same 467 anime images.

KID uses the full-set unbiased polynomial estimator over clean-fid Inception features rather
than the previous random-subset approximation. Per-clip and aggregate results retain this label.
The summary provides frame/keypoint/pair-weighted overall metrics and equal-weight per-clip
means, excluding the explicitly redundant window from both aggregates.

This is an owner-selected action-shot diagnostic. Source events can overlap prior training or
other compilations, and dense neighboring frames are correlated. Preserve the original frozen
benchmark and avoid treating changes across these datasets as evidence of improved weights.
Current model checkpoints are reused; no training is part of this job.

Per-clip caches are under `style_transfer_artifacts/action_shots_eval/part_1/`; final summaries,
metric CSVs, and combined videos are under `style_transfer_artifacts/runs/action_summary/`.
Each model run's `result.json` links to every clip cache and its exact metrics.

## Execution notes

The first task attempts failed before model loading because allocator statistics were reset
before CUDA initialization. Resetting was moved after model placement, including in the earlier
custom-media tester. The automatic retries processed clips, but individual
PNG publication dominated elapsed time. Those tasks were canceled and repair
`1001074086318789` restarted both tracks using one lossless frame archive per clip and existing
completed caches. Forty-six regression tests pass, including the cold-CUDA startup case, batched noise seeds, cut detection, overlap
handling, real video timing/audio retention, and source-flow reuse. Final outcomes will be
recorded here and in PROGRESS.md after the evaluation completes.

## Local execution

Both evaluation notebooks use the same `load_action_manifest()` function. An empty
`input_manifest` selects the Volume manifest in Databricks or
`<repo>/RawData/action_shots/manifest.csv` locally. Local media paths resolve beside that manifest,
so a copied dataset does not depend on another machine's absolute paths. Set
`S2A_INPUT_MANIFEST` to override it and `S2A_ARTIFACT_ROOT` to local prepared references
(with local `image_path` entries in `prepared/v1/testB.csv`) and trained checkpoints.
`load_data()` and `set_device()` supply the common model/data contract
and CUDA/MPS/CPU selection used by the other notebooks. CUDA bf16 autocast is used only on CUDA.
