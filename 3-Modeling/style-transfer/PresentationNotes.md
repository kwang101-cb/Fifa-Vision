# Presentation content: soccer broadcast to sports anime

This is a factual content brief for an agent that creates slide decks. Follow the presentation,
visual style, and formatting instructions already assigned to that agent. This document does
not prescribe a slide template, slide count, layout, or visual style. The presenter will supply
sample clips separately; no clips need to be sourced or embedded from this file.

Evidence snapshot: 2026-12-06. The original held-out comparison is complete. The additional
action-clip evaluation has completed CycleGAN; diffusion and the combined summary are still
running at this snapshot. Use the completed results below and retain the pending labels until
the corresponding results are verified.

## Project question and central narrative

Can we turn real soccer broadcasts into a modern sports-anime appearance while preserving
the action: player positions, bodies, kits, ball, pitch geometry, and camera framing?

We compare learning an unpaired translation from our own images with adapting an existing
anime diffusion model. There are no matched photographs and anime drawings of the same action.
The current experiments establish **image-model baselines applied frame by frame**. They do
not train a video model or enforce consistency between neighboring frames.

The main result is a tradeoff: diffusion produces stronger anime styling, while CycleGAN
preserves more measured structure. The strongest style-distribution score is not the most
faithful conversion. Data inspection also exposes why simply adding training time is unlikely
to fix the current checkpoints.

This brief covers the style-transfer project. The underlying shot dataset also supports a
separate goal-prediction project; goal labels, expected goals, and shot outcomes are not inputs
to either style-transfer model, and this presentation reports no goal-classification results.

## Training data: distinguish uploaded media from usable training examples

| Collection | Available source material | How this experiment uses it |
|---|---|---|
| Real soccer | 505 preliminary-training broadcast clips from the 2018/2022 World Cups; approximately 13 seconds each, 720p, 30 fps | Pixel frames for CycleGAN training and held-out evaluation |
| Anime | 141 videos: 53 Ao Ashi and 88 Blue Lock sources, including clips, promotional material, and full episodes | Anime frames for CycleGAN, LoRA adaptation, and the style-reference distribution |
| Additional action shots | 35 manually selected windows from three official FIFA/FOX highlight videos; 234 seconds total | Additional inference/evaluation only; no retraining on these windows |

The full raw collections are larger than the actual prepared training set:

| Prepared subset | Sampled entries | Unique images | Meaning |
|---|---:|---:|---|
| CycleGAN real domain A | 848 | 448 | Entries after matching camera-view proportions; some images repeat |
| CycleGAN anime domain B | 848 | 472 | Independently sampled, unpaired target images |
| LoRA anime candidates | 171 | 171 | Automatically selected images with template captions; not manually curated |
| Anime style references | 467 | 467 | Held-out source-video reference pool used for KID/CLIP-KID |
| Prepared soccer test manifest | 63 | 63 | Frames surviving preparation from 19 usable clips |

Four matches are held out from real-domain training. The frozen selection names 20 clips,
but only 19 have surviving prepared test frames. The initial comparison uses 55 frames from
those 19 clips, selected with the same up-to-four-frames-per-clip rule for every method.
Do not describe the benchmark as 20 successfully evaluated clips.

Anime full-episode sources are reserved for references; eligible short clips/promotional
sources provide training images. This is source-video separation. Episode-level provenance
and possible overlap between separately uploaded videos still need review.

## Transformations and exploratory data analysis

The preparation sequence is:

1. **Resolve sources and splits.** Read manifests and pixel paths, exclude shootout entries,
   and split real soccer by match so clips from one match do not cross train/test boundaries.
2. **Restrict the original soccer interval.** The shot occurs at second 10. Preparation uses
   footage only through second 8, two seconds before the shot. This preserves a leakage-safe
   source release shared with the broader vision project. The separate manual action-shot
   diagnostic intentionally retains complete requested goal/replay/celebration windows.
3. **Detect camera scenes.** Split broadcasts into scenes and discard short transition scenes
   during training preparation. Frame manifests retain source video, timestamp, and scene.
4. **Sample and standardize.** Extract stills at roughly 1 fps on a 960×540 working grid. This
   reduces near-duplicate frames and makes comparisons use the same pixel geometry.
5. **Handle broadcast graphics.** Estimate static overlay regions from temporal variation and
   edges, then inpaint them for model inputs. Video exports restore detected original overlays.
6. **Clean anime images.** Reject detected text in the bottom 20% using OCR, deduplicate stills
   with perceptual hashes, and use CLIP to identify camera views and reject abstract/irrelevant
   imagery. These are imperfect filters, not verified human annotations.
7. **Inspect and balance.** Save camera-view histograms and sample grids. Resample CycleGAN's
   two domains toward the same view mix to reduce framing differences between domains.
8. **Build the LoRA selection.** Keep distinct anime candidates and add captions beginning with
   `s2a_style,` followed by a generic content description. The exploratory run uses the 171
   candidates with `reviewed_data=false`; the captions are not detailed human scene captions.

CycleGAN has the same sampled counts in each domain: **382 wide, 297 medium, 127 close-up,
42 crowd**, approximately 45% / 35% / 15% / 5%. This is distribution matching by resampling;
it does not create additional unique images.

LoRA's observed selection is **6 wide, 105 medium, 45 close-up, 15 crowd**. The trainer imposes
no close-up cap or quota. The 26.3% close-up share describes this selection, not a training rule.

### What EDA revealed

The most consequential finding came from looking at the images behind the labels. All 382
sampled wide anime entries trace back to **six unique images**. They show grass/shoe detail,
an empty indoor pitch, beach aerials, a credits/aerial image, and a ball against the sky.
They do not supply the intended variety of wide match action. Rebalancing amplifies these
mistakes: each of those six images appears about 64 times per nominal epoch on average.

Subtitles, credits, and logos also survived filtering. The anime reference set has only four
images labeled wide out of 467, so its camera-view mix poorly represents wide broadcast action.
There is a difference between a dataset meeting a numerical count and covering the right content.

The pilot limits extraction from eligible training anime to the first 180 seconds and 256
candidate frames per source. More relevant footage may already exist in the uploaded material.
The original target was 3,000–6,000 diverse frames per CycleGAN domain and 1,000 anime references;
the current prepared release is smaller. The 171-image LoRA set meets the intended rough size
range of 150–300, but relevance, caption quality, and diversity remain deficient.

## Baselines and architectures

### Sanity-check and classical baselines

- **Identity:** output equals input. Establishes perfect content preservation and the original
  footage's distance from the anime reference distribution.
- **Cartoon filter:** bilateral smoothing plus an edge mask. A non-learned appearance baseline
  that tests whether simple image processing is enough.

### Track A: image CycleGAN

Two ResNet-9 generators learn real→anime and anime→real translation. Two 70×70 PatchGAN
discriminators distinguish generated images from real samples of each domain. The domains
are unpaired: a soccer frame is not matched to an equivalent anime scene.
Each generator has an initial convolution, two downsampling stages, nine residual blocks,
and two upsampling stages ending in an RGB image. Instance normalization is used. PatchGAN
judges local patches rather than producing one whole-image realism score.

- Adversarial loss encourages target-domain appearance.
- Cycle consistency encourages a translated image to reconstruct its original content after
  translation back through the other generator.
- Identity loss discourages unnecessary changes when an image is already in the target domain.

This experiment starts from random weights. The pinned architecture code is bundled locally;
training does not clone a GitHub repository at runtime. Optional compatible Hugging Face
generator initialization exists but was not used for this checkpoint.

### Track B: pretrained anime diffusion plus LoRA

The base is **`gsdf/Counterfeit-V3.0`**, an anime fine-tune in the Stable Diffusion 1.5 family.
It contains a VAE, text encoder, and denoising UNet. Rank-32 LoRA adapters update the UNet's
attention projections; the original UNet weights, text encoder, and VAE stay frozen.

Training encodes anime stills to latents, adds noise at sampled diffusion timesteps, and learns
the denoising target conditioned on captions. The `s2a_style` trigger associates the learned
appearance with the content descriptions. Real soccer is not needed for this LoRA training;
it enters as the image-to-image input at evaluation time.

Compare two diffusion variants using the same base, input, prompt, seed, and settings:
**adapter disabled** versus **trained adapter enabled at scale 1**. This isolates adapter effects.
At inference the source image is VAE-encoded, partially noised according to img2img strength,
denoised with the text-conditioned UNet, and VAE-decoded back to pixels.
The evaluated pipeline is ordinary img2img. ControlNet, AnimateDiff, and temporal CycleGAN
are not part of the reported results. Temporal model development is deferred by the owner.

## Training techniques and actual run budgets

| Setting | CycleGAN | Diffusion LoRA |
|---|---|---|
| Visual training unit | One real and one independently selected anime crop | One captioned anime image per microbatch |
| Geometry | Resize to 960×540, random 360×360 crops and horizontal flips | Aspect-ratio buckets, including 768×448 and portrait/square shapes |
| Optimizer | Adam, learning rate 2e-4, betas 0.5/0.999 | AdamW, learning rate 1e-4, weight decay 0.01 |
| Main training controls | Least-squares GAN; cycle weights 10 each direction; identity coefficient 0.5, giving effective weight 5 per direction; 50-image replay pools | Rank 32; accumulate 4 microbatches/update; 100-step warmup; gradient checkpointing; gradient clipping; CUDA bf16 UNet autocast |
| Intended schedule | 100 constant-rate epochs plus 100 decay epochs | 3,000 total optimizer updates |
| Initial execution | 500-update throughput pilot | 500-update throughput pilot |
| Completed checkpoint | 21,345 updates, approximately 25.2/200 epochs | 3,000 updates |
| Continuation after pilot | 20,845 new updates in 7,207 seconds; stopped at the 120-minute budget | 2,500 new updates in 4,786 seconds; stopped at the update target |

The initial pilots measured about 2.08 CycleGAN updates/sec and 0.50 LoRA updates/sec. The
configured 200-epoch CycleGAN schedule projected about 22.7 hours at its pilot throughput;
that full schedule was not run. Equal optimizer-step counts do not mean equal computation
or equal image exposure across these architectures.

Each LoRA candidate is presented roughly 70 times on average across 3,000 updates with
accumulation four. More updates do not repair mislabeled or repetitive data, and completing
200 CycleGAN epochs is not itself evidence of a good model.

The tracks use separate H100 80 GB runtimes in Databricks, one GPU per track, with Standard
environment version 6. MLflow records configurations, seeds, model revisions, losses, throughput,
checkpoints, evaluation manifests, metrics, and samples. Checkpoints save optimizer/random states
for resume. The Counterfeit weights are loaded as a pinned single-file checkpoint with separately
pinned SD1.5 component configs; training and inference share this loader.

## Evaluation: what each measure answers

| Measure | Question | Direction and limitation |
|---|---|---|
| Inception KID | Does the output distribution resemble the anime references? | Lower; sensitive to reference content/view mix, not a geometry guarantee |
| CLIP-KID | Is there a similar improvement in semantic-feature distribution? | Lower; also a distribution-level score |
| Pose PCK@0.1 | Do matched players retain detectable keypoints within 10% of bounding-box size? | Higher; detector failures and tiny players limit coverage |
| DINOv2 patch similarity | Is spatial visual structure preserved relative to the input? | Higher; not a direct test of ball/identity correctness |
| Input-flow warping error | How consistent are outputs under motion estimated from the original frames? | Lower, compared with the input's own error; source cuts/transitions and sampling matter |
| Paired images/videos | Are players, ball, kits, pitch, and appearance convincing together? | Human review complements the quantitative scores |

Identity should have PCK and DINO equal to 1. Some wide source frames have no usable detected
keypoints: their PCK is undefined, not proof that every player was preserved. The benchmark is
small, the anime references have composition problems, and no confidence intervals were
computed. Avoid treating small KID differences as conclusive.

## Initial baseline evaluations and completed learned-model comparison

All rows below use the **same 55 held-out soccer frames from 19 clips**, with 467 anime references.
Identity and cartoon were evaluated first; the learned checkpoints were then evaluated on
those same inputs. Diffusion settings are strength 0.5, 30 requested inference steps, guidance
7.5, scale-1 LoRA when enabled, and matched seeds/prompts/precision.

| Method | KID ↓ | CLIP-KID ↓ | Pose PCK ↑ | DINO ↑ | Sparse-frame warping ↓ | Model sec/frame |
|---|---:|---:|---:|---:|---:|---:|
| Identity | 0.1464 | 0.0024 | 1.0000 | 1.0000 | 0.0514 | — |
| Cartoon filter | 0.1595 | 0.0022 | 0.5788 | 0.7232 | 0.0922 | — |
| CycleGAN | 0.1226 | 0.0020 | 0.6739 | 0.8244 | 0.0717 | 0.0302 |
| Diffusion base | 0.1073 | 0.0019 | 0.3462 | 0.6320 | 0.1318 | 1.0022 |
| Diffusion + LoRA | 0.0885 | 0.0016 | 0.2989 | 0.6060 | 0.1365 | 1.0741 |

Timing excludes model loading, I/O, and scoring. Sparse-frame warping uses the sampled still
pairs; it must not be presented as a dense-video stability result.

Interpretation supported by both metrics and visual inspection:

- The simple cartoon filter does not improve Inception KID over the original photographs.
- CycleGAN improves KID and preserves more measured content than either diffusion variant,
  but outputs remain substantially photographic with green casts and patchy pitch textures.
- The pretrained diffusion base already supplies substantial anime appearance. LoRA lowers
  KID further, while pose, DINO, and warping deteriorate. Lower distribution distance therefore
  does not establish a better action-preserving transfer.
- Uncontrolled diffusion changes faces, kit lettering, players, and pitch geometry. The current
  checkpoints do not achieve the project's combined appearance/content objective.

### Explain the original validation-image confusion

CycleGAN's training grid translates 16 real held-out input frames. Its source paths and
timestamps are recorded. Diffusion's original training grid contains **four text-to-image
prompt generations**, with no source photograph. Those grids answer different questions.

Matched prompt/seed comparisons show that the 3,000-step adapter can introduce collage/kit-sheet
layouts and fake branding. A saved 500-step wide-match preview is more coherent than the
3,000-step preview on that prompt. This motivates checkpoint selection and data repair; it
does not establish that 500 steps is optimal across all inputs.

## Additional manual action-clip diagnostic

The new inputs explore closer real-world action/replay framing, which is easier to find in
the available anime than consistent broadcast-wide match scenes. They are not new training
data and do not replace the frozen benchmark. The FOX video's title mentions 2026; retain
the recorded source provenance rather than inferring the year of every depicted event.

All 35 requested windows are downloaded and verified in the Volume. Both overlapping windows
are retained for viewing; one contained three-second window is excluded from aggregate scores.
That gives **2,808 unique sampled frames per method**, with **2,772 frames from 34 windows** in
aggregate. Sampling covers every window at 12 unique fps, repeated for 24 fps playback.
Detected cuts are excluded from motion-error pairs. Available audio and detected overlays are
restored in exports. Continuous playback still consists of independent image predictions.

Verified completed CycleGAN diagnostic:

| Method | KID ↓ | CLIP-KID ↓ | Pose PCK ↑ | DINO ↑ | Dense warping ↓ |
|---|---:|---:|---:|---:|---:|
| Input / identity | 0.1021 | 0.0028 | 1.0000 | 1.0000 | 0.0166 |
| CycleGAN | 0.0979 | 0.0023 | 0.6602 | 0.8849 | 0.0286 |

This covers 2,662 valid within-scene consecutive pairs, with approximately 90.7% mean valid-flow
pixel coverage. CycleGAN's output warping error is about 1.72 times the input's. The diagnostic
still shows weak anime conversion, green shifts, and pitch artifacts. Diffusion and final
combined-video results remain pending at this evidence snapshot; do not fabricate those rows.

The new diagnostic uses a full-set unbiased KID estimator, unlike the earlier random-subset
approximation, and different inputs/density/precision settings. Neighboring frames are
correlated, and match/event independence is not certified. **Do not compare the two tables
as evidence that training improved the weights**: exactly the same checkpoints are reused.

## Conclusions and scope of next work

The practical achievement is a reproducible two-track training/evaluation pipeline with traceable
inputs and a measured style-versus-content tradeoff. The model-quality result is exploratory:
the existing data and checkpoints do not yet deliver reliable anime soccer conversion.

For the next image-model experiments, repair anime relevance/labels/graphics/captions first,
mine more suitable frames from existing footage, and compare saved LoRA checkpoints or lower
adapter scales on fixed inputs. A focused set of closer real action shots can test a narrower
use case without claiming wide-broadcast generalization. Structural conditioning is a later
image-model option. Temporal architecture/training work is explicitly deferred; do not present
it as implemented, trained, or an achieved result.

## Evidence and follow-up references

- [WriteUp.md](WriteUp.md): compact methodology narrative and current evidence.
- [EVALUATION.md](EVALUATION.md): complete 55-frame results, visual audit, validation provenance.
- [ACTION_SHOTS.md](ACTION_SHOTS.md): manual source windows, transfer, continuous evaluation.
- [PROGRESS.md](PROGRESS.md): training/run history and implementation status.
- [Preparation config](configs/preparation.yaml), [CycleGAN config](configs/cyclegan.yaml),
  [diffusion config](configs/diffusion.yaml): exact configured settings; executed overrides are
  recorded in MLflow/run configs.
- Actual prepared counts: `prepared/v1/balanced_histograms.json`, `trainA.csv`, `trainB.csv`,
  `testA.csv`, `testB.csv`, and `lora_candidates.csv` in the artifacts Volume.
- Artifact Volume: `/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/`.
- CycleGAN trained checkpoint run: `87ec5dfc439c48cabe721c089dd490f4`.
- Diffusion trained checkpoint run: `135e8752bbdb4487bdd51c6b1d232054`, export `step_003000`.
- Original comparison: `runs/testing_cyclegan/95ab06912eae4807b042cf850ebcf769/` and
  `runs/testing_diffusion/181740f0635f43719076bd315dd3a28c/`.
- Action diagnostic [Databricks job run](https://fevm-kwang-serverless-stable.cloud.databricks.com/jobs/793870603847452/runs/287737964782169?o=7474650239219790).
- Completed action CycleGAN results: `runs/action_cyclegan/972c7e8aae79440384520b324c6a51dc/result.json`.

The presenter supplies the sample clips separately. Describe their experimental condition
accurately using the metadata above, and do not invent missing results, sample sizes, controlled
conditioning, or temporal-model capabilities.
