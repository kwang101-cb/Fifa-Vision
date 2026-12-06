# Soccer-to-Anime Style Transfer: Key Ideas and Current Evidence

Working narrative, updated 2026-12-05. [README.md](README.md) covers execution and storage,
configuration files hold exact settings, and [PROGRESS.md](PROGRESS.md) records runs and repairs.

## What we are comparing

The goal is to give soccer broadcasts a sports-anime appearance while preserving players, the
ball, pitch, kit colors, and framing. We begin with individual frames to establish appearance
and content-preservation baselines before adding temporal consistency. Two approaches compare
learning a translation from our data with adapting a pretrained generative model:

| Track | Starting point | What is trained |
|---|---|---|
| CycleGAN | Randomly initialized ResNet-9 generators and PatchGAN discriminators | Two generators and two discriminators, using unpaired soccer and anime images |
| Diffusion LoRA | Pretrained anime checkpoint gsdf/Counterfeit-V3.0, from the SD1.5 family | Rank-32 UNet attention adapters, using anime images and captions |

Pixels are the visual inputs. Structured soccer fields support sampling and evaluation. The
LoRA learns from anime stills; soccer frames become image-to-image inputs during later evaluation.

## Making the datasets comparable

Sources comprise 505 preliminary-training soccer clips and 141 owner-supplied anime videos,
stored in separate Unity Catalog Volumes, with derived artifacts in a third. Shared loading
functions provide the same data contract locally and in Databricks.

Soccer sampling ends two seconds before the shot, capped at eight seconds into each clip, to
exclude outcome-revealing footage. We split at camera cuts, discard short transitions, sample
at 1 fps at 960×540, and mask/inpaint broadcast graphics. Four matches are reserved for
evaluation, supplying 20 clips; training uses the other matches.

Anime cleaning combines scene splitting, OCR text rejection, and perceptual deduplication to
reduce subtitles and repeated drawings. Pretrained CLIP labels camera views and helps exclude
unrelated or abstract imagery. Full episodes provide reference images; eligible shorter sources
provide training images. Episode overlap still needs review, and filtering can reduce the
reference set below its 1,000-image target.

CycleGAN resamples both domains toward 45% wide, 35% medium, 15% close-up, and 5% crowd to reduce
framing differences as a confound. LoRA uses a separate image selection with no close-up cap or
quota in benchmark or full training. Its 171 candidates contain only 6 wide views. Reviewing
labels and improving relevant coverage matter more than enforcing an arbitrary percentage;
repeated sampling adds no new visual diversity.

Serial remote reads and writes were slow, so eight video workers now stage and decode locally,
feed batched filtering, and publish concurrently. Completion records and fingerprints allow
reuse. Progress at 25%, 50%, 75%, and 100% per domain records throughput, timing percentiles,
and frame counts. Preparation and baseline scoring are separate tasks so their costs are visible.

## Why the training works this way

CycleGAN handles the absence of matched broadcast/anime drawings. One generator translates
soccer to anime and another translates back. Adversarial losses encourage the target appearance;
cycle consistency encourages recoverable content; identity loss discourages unnecessary changes.
Random crops vary training views, image pools stabilize discriminator updates, and fixed held-out
frames support comparisons. The architecture code and license are bundled and pinned, removing
runtime Git cloning. Compatible Hugging Face weights are optional; this experiment starts from
random weights.

Diffusion starts with Counterfeit-V3.0 for its anime appearance and SD1.5 compatibility with the
planned ControlNet and AnimateDiff stages. LoRA adapts it through small attention updates while
the original UNet, text encoder, and VAE stay frozen. Training adds noise to encoded anime images
and learns the denoising target conditioned on content captions. The s2a_style trigger associates
the desired appearance with varied scenes. Template captions still need refinement for the
curated training set. Aspect-ratio buckets preserve geometry; gradient accumulation,
checkpointing, and bf16 UNet autocast control memory use. Both tracks begin with 500-step pilots;
their optimizer steps represent different amounts of work and are not directly comparable.

Counterfeit is a single checkpoint, not a Diffusers component directory. Confusing those formats
caused the loading failure. The shared loader now uses from_single_file() with separately pinned
SD1.5 architecture, tokenizer, and scheduler configs; Counterfeit remains the weight source.
Exports record both revisions and the checkpoint filename so resume and inference use the same
base. Shot proportions are logged without enforcing the former 20% close-up heuristic, which
has no technical necessity for LoRA.

## What is verified, and what remains

Convincing appearance can coexist with misplaced players or an erased ball. Evaluation therefore
combines anime-distribution similarity (KID and CLIP-KID), content preservation (pose PCK and
DINOv2), and warping error under input-estimated motion, grouped by shot type. Identity and
cartoon-filter baselines establish reference behavior. The baseline harness is operational;
learned-model quality comparisons remain. Sparse-still measurements do not establish dense-video
consistency.

Each track has its own H100 80 GB on Standard environment v6. MLflow records configurations,
seeds, provenance, losses, throughput, memory, samples, and checkpoints. Optimizer and random
states support resume. Preparation and baseline scoring precede parallel training; repairs
reuse successful tasks. Benchmarks estimate longer-run cost, with owner approval required for
training projected above two hours.

CycleGAN completed 500 steps at about 2.08 iterations/second, saving a checkpoint and samples;
its full configured schedule projects to 22.7 hours. After the loader correction, diffusion loaded
the base in 13.6 seconds and was verified at optimizer step 86 with loss 0.0389. These are recorded
observations establishing execution, not visual quality or completion of the diffusion benchmark.
Twenty-six regression tests passed; run identifiers and artifact locations are recorded in
[PROGRESS.md](PROGRESS.md).

Next we inspect outputs and compare learned models with the common metrics. Pretrained lineart,
depth, and pose ControlNets will guide diffusion geometry; AnimateDiff will add motion handling.
Temporal CycleGAN training, dense temporal datasets, complete video export, and optional Wan
experiments remain later work. Final conclusions must account for limited wide-view diversity,
automatic filtering errors, anime provenance, and the small selection of FIFA-uploaded matches.

[Preparation settings](configs/preparation.yaml) · [CycleGAN settings](configs/cyclegan.yaml) ·
[Diffusion settings](configs/diffusion.yaml) · [Original requirements](../AGENTS.md)
