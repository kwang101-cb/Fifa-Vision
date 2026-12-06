# Checkpoint evaluation — 2026-12-06

Both jobs succeeded operationally. CycleGAN stopped at its time budget, while LoRA completed
its configured update target. Passing a job does not establish visual quality.

| Model | Final state | What was trained |
|---|---|---|
| CycleGAN | 21,345 total updates; 7,207 seconds in the continuation | About 25.2 of 200 planned epochs on 848 sampled entries/domain |
| Diffusion LoRA | 3,000 total updates; 4,786 seconds for the last 2,500 | Rank-32 adapters on 171 unreviewed candidates; base weights frozen |

## What the saved validation images mean

CycleGAN's `samples.png` contains 16 real-to-anime predictions from the frozen soccer test
manifest. The run's `samples.csv` pairs each generated `image_path` with its exact `input_path`,
original `source_path` video, and `timestamp_s`. The preview still looks largely photographic,
with altered grass/kit colors and texture artifacts rather than convincing anime rendering.

Diffusion's `validation.png` is text-to-image generation from four `validation_prompts` in the
saved `config.yaml`, using seed 3407 plus the prompt index and 20 denoising steps. There is no
source photograph behind that grid. It shows repeated figures, kit sheets, malformed people,
and fake lettering. Those samples test prompt generation, not soccer-image preservation.

The same wide-match prompt produces a stadium/action scene at 500 updates and a collage of
figures at 3,000. The comparison with adapter-disabled generation isolates an adapter regression
on these prompts. Saved earlier checkpoints deserve comparison before further updates.
`reviews/20261206/checkpoint_timeline.png` presents base, 500-update, and 3,000-update previews.

Completed checkpoint directories, relative to the artifact volume's `runs/`:

- `cyclegan/87ec5dfc439c48cabe721c089dd490f4/`
- `diffusion/135e8752bbdb4487bdd51c6b1d232054/`

## Concrete data problems

The 382 sampled wide anime entries in CycleGAN come from only six unique images. Inspecting
all six shows grass/shoe detail, an empty indoor pitch, two beach aerials, a credits/aerial shot,
and a ball against the sky. These are unsuitable examples of the intended wide match framing.
The automatic labels are wrong or insufficiently specific. Subtitles, credits, and watermarks
also survived filtering; the target previews already contain fake text.

LoRA uses those same six wide examples among its 171 images. At 3,000 updates with accumulation
four, training gives roughly 70 image presentations per candidate on average. Limited diversity,
incorrect labels, retained graphics, and generic class-based captions are credible causes of
poor results. Adapter-disabled comparisons are needed before attributing every defect to LoRA.
The visual audit is saved at `reviews/20261206/training_audit.png` in the artifact volume.

Correct these inputs in a new prepared release; preserve `prepared/v1` and its frozen test split.
Use actual pitch/action frames and accurate content captions, inspect samples before resampling,
and exclude retained graphics and irrelevant scenes. Extra iterations on these images alone
will not supply the missing visual diversity. No new training was started for this evaluation.

## Matched-input evaluation

Evaluation job `161657092157220`, initial run `1094209467074786`, processes the same 55 prepared
frames from 19 usable held-out clips as the existing baselines. It compares CycleGAN, the pinned
diffusion base with its adapter disabled, and that same base with the trained LoRA at scale 1.
Diffusion uses img2img strength 0.5, 30 steps, guidance 7.5, and matched seeds/prompts/precision.
This is an uncontrolled img2img diagnostic; the planned ControlNet stage is not implemented here.
An additional text-only comparison repeats the original four prompts with LoRA disabled/enabled.

Each track logs exact input/output CSVs, paired grids, metrics, timing, and a short video to a
separate `testing_*` MLflow experiment and `runs/testing_*/<run_id>/` directory. Both evaluation
tasks completed successfully. KID/CLIP-KID, pose PCK, and DINO measure
different properties; a style-distance improvement does not establish preserved players/ball.
References have only 467 frames, with four labeled wide images. Wide-view source pose detection
was empty in the baseline, so its undefined PCK must remain undefined. Sparse 1 fps still metrics
do not establish 12 fps video consistency.

| Method | KID ↓ | CLIP-KID ↓ | Pose PCK ↑ | DINO ↑ | Sparse-frame warping ↓ | Model seconds/frame |
|---|---:|---:|---:|---:|---:|---:|
| Original / identity | 0.1464 | 0.0024 | 1.0000 | 1.0000 | 0.0514 | — |
| Cartoon filter | 0.1595 | 0.0022 | 0.5788 | 0.7232 | 0.0922 | — |
| CycleGAN | 0.1226 | 0.0020 | 0.6739 | 0.8244 | 0.0717 | 0.0302 |
| Diffusion base | 0.1073 | 0.0019 | 0.3462 | 0.6320 | 0.1318 | 1.0022 |
| Diffusion + LoRA | 0.0885 | 0.0016 | 0.2989 | 0.6060 | 0.1365 | 1.0741 |

Prediction latency excludes input/output, model initialization, and scoring. The identity row
is a content-preservation sanity check, not a stylization competitor. The input warping reference
is 0.0514 for every method. Sparse-frame warping describes the sampled still pairs, not the dense
video previews. The first evaluation did not explicitly log allocator peak memory; MLflow retains
sampled system memory metrics, and subsequent testing runs log the allocator peak directly.

CycleGAN preserves more measured structure than either uncontrolled diffusion variant, but its
appearance is still photographic and its grass develops patchy color/texture. Diffusion plus
LoRA gives the smallest anime-distribution distance while scoring worst on pose/DINO and
warping. The paired frames show moved/missing players, altered pitch geometry, and kit changes.
The reference distribution is small and has a different view mix, so a low KID cannot establish
that the image is a successful, structure-preserving anime conversion. These checkpoints do not
meet the project's combined appearance/content goal. KID values are point estimates on this
small reference set; no confidence intervals were computed, so small gaps are not conclusive.

Results are saved under the artifact volume:

- `runs/testing_cyclegan/95ab06912eae4807b042cf850ebcf769/`
- `runs/testing_diffusion/181740f0635f43719076bd315dd3a28c/`
- `reviews/20261206/metrics_summary.json` contains full overall/per-shot-type metrics together.

Open the [CycleGAN evaluation run](https://fevm-kwang-serverless-stable.cloud.databricks.com/ml/experiments/3598074184210190/runs/95ab06912eae4807b042cf850ebcf769?o=7474650239219790)
or [diffusion evaluation run](https://fevm-kwang-serverless-stable.cloud.databricks.com/ml/experiments/3598074184210191/runs/181740f0635f43719076bd315dd3a28c?o=7474650239219790).
Artifacts include `comparison.png`, diffusion `text_comparison.png`, metric JSON files, and
`video/comparison.mp4`. The volume directories also contain all generated frames and manifests.

## Test your own images or videos

Open the separate notebooks:

- [03_test_cyclegan](https://fevm-kwang-serverless-stable.cloud.databricks.com/?o=7474650239219790#notebook/3598074184210187)
- [04_test_diffusion](https://fevm-kwang-serverless-stable.cloud.databricks.com/?o=7474650239219790#notebook/3598074184210188)

Upload your media through Data Explorer to
`/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/user_inputs/`.
Run the dependency/setup cells once, then set `input_path` to the full image, image-directory, or
video path; set `evaluate=false` for a quick preview and run the final inference cell. Widget values
are re-read on each execution. Leave `input_path` empty to use the frozen test set. Each notebook
starts by displaying the original validation provenance and ends with the new comparison grid.
For diffusion, `compare_base=true` shows adapter-disabled and learned outputs. Adjust `strength`
(try 0.35–0.5), `lora_scale` (try 0.25–1.0), and the content `prompt` explicitly.

Use GPU compute for interactive Databricks execution. Alternatively open the saved
[evaluation job](https://fevm-kwang-serverless-stable.cloud.databricks.com/jobs/161657092157220?o=7474650239219790),
choose **Run now with different parameters**, and set `input_path` and `evaluate=false` there.
The job already assigns each track an H100 and environment v6. For example, the following runs
only diffusion on one image using a lower adapter scale and less denoising:

```bash
databricks jobs run-now --json '{"job_id":161657092157220,"only":["evaluate_diffusion"],"job_parameters":{"input_path":"/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/user_inputs/my_image.png","evaluate":"false","strength":"0.35","lora_scale":"0.5"}}' --no-wait --profile KWANG_FEVM
```

For video, set `start_s` and `duration_s` (default three seconds). The runner samples at the shared
12 fps and repeats frames for 24 fps playback, masks/restores detected static overlays, copies
available audio, and writes `video/output.mp4` plus `video/comparison.mp4`. A fixed diffusion seed
reduces random variation but supplies no temporal constraint. These are independent-frame video
baselines; temporal CycleGAN and integrated AnimateDiff inference remain future stages. Expect
flicker and geometry drift. The existing motion-pipeline constructor is not a complete video runner.

Local use runs the same notebooks with `S2A_ENVIRONMENT=local`, local raw-data/artifact roots,
and explicit `S2A_CHECKPOINT` or `S2A_LORA_PATH` pointing to downloaded trained weights. Set
`S2A_INPUT_PATH` and `S2A_EVALUATE=false`; the notebook selects CUDA, MPS, or CPU as available.

## Improve the next experiment

Prioritize data repair over extending the current checkpoints. First mine the existing uploaded
videos: the pilot used only the first 180 seconds of eligible training sources and assigned full
episodes to references. A new release can use non-held-out episodes for training after resolving
episode provenance and excluding overlapping clips. Keep the current frozen evaluation intact.

Seek actual wide/medium match action: multiple visible players, a visible ball, pitch markings,
running/passing, and pans. Grounded Ao Ashi scenes fit this framing; heavily filtered Blue Lock
action can complement them. Diversify kits, stadiums, camera distances, and lighting. Exclude
credits, opening sequences, effects, irrelevant landscapes, subtitles, logos, and near duplicates.
Temporal data should contain uninterrupted action at the shared 12 fps, without camera cuts.

The existing specification's 3,000–6,000 varied stills/domain for CycleGAN and 150–300 strong,
accurately captioned LoRA images are useful targets. LoRA already has enough images numerically;
the missing ingredients are relevance, variety, and captions. More real footage is lower priority
than fixing anime coverage and making proper use of the 505 soccer clips already available.

After data repair, benchmark again because dataset size changes epoch cost. Train CycleGAN in
bounded segments with fixed input/output grids and style/content metrics; extend when those
improve, rather than assuming 200 epochs must be completed. For LoRA, compare already saved
500/1,000/1,500/2,000/2,500/3,000-step exports with the same inputs before adding updates. An earlier
checkpoint or lower adapter scale may be preferable. Finally, add the planned ControlNet geometry
conditioning, then temporal models; extra image-training epochs do not provide motion consistency.

The 200-epoch setting is a schedule, not a quality requirement. Current resampling exposes each
of the six unsuitable wide frames about 64 times per epoch on average, or roughly 1,600 times
by the final checkpoint. The problem is not simply too few passes. After data repair, checkpoint
selection and style/content validation should determine how far to extend training. For tiny
players and the ball, control maps computed at adequate input resolution and targeted refinement
are also important; global style distances and whole-frame losses do not directly protect them.
