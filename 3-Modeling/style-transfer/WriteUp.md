# Soccer-to-Anime Style Transfer: Key Ideas and Current Evidence

Working narrative, updated 2026-12-06. [README.md](README.md) covers execution and storage,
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
evaluation, with 20 selected clips; 19 currently have usable prepared frames. Training uses
the other matches. The missing evaluation coverage needs investigation without silently
changing the frozen selection.

Anime cleaning combines scene splitting, OCR text rejection, and perceptual deduplication to
reduce subtitles and repeated drawings. Pretrained CLIP labels camera views and helps exclude
unrelated or abstract imagery. Full episodes provide reference images; eligible shorter sources
provide training images. Episode overlap still needs review, and filtering can reduce the
reference set below its 1,000-image target; the current pilot has 467 reference frames.

CycleGAN resamples both domains toward 45% wide, 35% medium, 15% close-up, and 5% crowd to reduce
framing differences as a confound. LoRA uses a separate image selection with no close-up cap or
quota in benchmark or full training. Its 171 candidates contain only 6 wide views. Reviewing
labels and improving relevant coverage matter more than enforcing an arbitrary percentage;
repeated sampling adds no new visual diversity.

The CycleGAN pilot has 848 sampled entries per domain, representing 448 unique soccer frames
and 472 unique anime frames. This is enough to exercise training, but below the planned
3,000–6,000 frames per domain. More footage being uploaded does not by itself mean more
diverse training images survived extraction and filtering.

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
cartoon-filter baselines establish reference behavior. The baseline harness and matched-input learned-model comparison are operational.
Sparse-still measurements do not establish dense-video consistency.

Each track has its own H100 80 GB on Standard environment v6. MLflow records configurations,
seeds, provenance, losses, throughput, memory, samples, and checkpoints. Optimizer and random
states support resume. Preparation and baseline scoring precede parallel training; repairs
reuse successful tasks. Benchmarks estimate longer-run cost, with owner approval required for
training projected above two hours.

After successful 500-update pilots, the owner authorized a bounded continuation. CycleGAN
reached 21,345 total updates, about 25 of 200 planned epochs, and stopped after 7,207 seconds.
LoRA completed its 3,000-update target, taking 4,786 seconds for the final 2,500 updates. It used
the unchanged 171 candidates through an explicit override that records reviewed_data=false.
This represents roughly 70 presentations per candidate image; the successful exit establishes
execution, not visual quality. No automatic training continuations are scheduled.

The visual audit exposes a preparation failure. CycleGAN's 382 sampled wide anime entries come
from six unique images: grass/shoe detail, an empty indoor pitch, two beach aerials, a credits
shot, and a ball against the sky. These do not represent wide match action. Subtitles and logos
also survived filtering. Repeating such images cannot provide the missing variation, so fixing
labels, relevance, graphics removal, and captions takes priority over adding epochs. Useful
action should first be mined from the uploaded videos; the pilot limited training extraction to
the first 180 seconds and reserved full episodes for references.

Validation provenance matters. CycleGAN's grid translates 16 prepared soccer test frames; its
samples.csv records their input paths, original videos, and timestamps. The result remains
largely photographic, with color and texture artifacts. Diffusion's original validation.png
contains four text-to-image generations, without source photographs. Repeating those prompts
with matched seeds and the adapter disabled/enabled shows that the learned adapter introduces
collage/kit-sheet layouts and fake branding on this prompt set. More LoRA updates are not the
first intervention to try; saved earlier checkpoints and lower adapter scales can be compared.

Separate testing notebooks now restore the saved weights, expose sources, and accept custom
images, directories, or video paths locally and in Volumes. Matched-input evaluation compares
CycleGAN, the diffusion base, and base plus LoRA on the same 55 frames from 19 usable held-out
clips. Diffusion currently uses an explicitly labeled img2img diagnostic without ControlNet.
Both diffusion variants can displace players and distort pitch lines, motivating the planned
lineart/depth/pose conditioning. Wide-view source pose detection is empty in this snapshot;
undefined PCK cannot be interpreted as successful preservation. Full numerical results and
source instructions are recorded in [EVALUATION.md](EVALUATION.md).

The completed comparison gives KID/PCK of 0.1226/0.6739 for CycleGAN, 0.1073/0.3462 for the
diffusion base, and 0.0885/0.2989 with LoRA. LoRA improves the style-distribution metric while
losing more measured structure. CycleGAN preserves more structure but still misses the desired
appearance. This is why model selection combines metrics with paired images and failure cases.

Three-second video examples process 36 unique frames at 12 fps, restore detected static overlays,
copy available audio, and repeat frames for 24 fps output. They demonstrate independent-frame
inference; a fixed diffusion seed supplies no temporal constraint. Temporal CycleGAN, integrated
AnimateDiff experiments, and optional Wan remain later work. The next
training decision should follow data repair and fixed-checkpoint style/content comparisons,
while preserving match/episode holdouts and the original prepared release.

## Testing closer action over complete clips

The owner selected 35 timestamp windows from official FIFA/FOX World Cup highlights to test
framing closer to the available anime action. We downloaded precisely those windows, preserved
source URLs/times, and verified their upload to the private Volume. They total 234 seconds;
one contained window is retained for viewing but excluded from aggregate scores. These are
selected diagnostics with possible event/training overlap, so they supplement the frozen
benchmark and never become goal-prediction inputs.

Both saved checkpoints now process every window at 12 unique frames per second, with repeated
24 fps playback and original audio. Scene detection prevents optical-flow scoring across cuts;
each scene has its own overlay mask. CycleGAN runs on one H100 while the other compares the
unchanged diffusion base with its 3,000-step adapter at matched settings/seeds. Continuous
sampling reveals instability over motion; the models still predict each frame independently.
The CPU summary renders source/CycleGAN/base/LoRA four-panel videos for all requested windows.

We keep the same 467 anime references and report style, structure, and dense temporal metrics.
The new full-set unbiased KID estimator differs from the prior random-subset approximation,
and neighboring frames are correlated. Score changes across these tests cannot be attributed
to better weights. Overall scores weight frames, keypoints, or temporal pairs as appropriate;
per-clip means provide a second view without letting longer windows dominate.

Per-clip caches preserve completed work across repairs. Local staging, batched inference, reused
source flow, and lossless frame archives reduce I/O overhead; an initial run showed that writing
individual PNGs to the Volume could dominate model inference. Final comparisons and findings
are recorded in [ACTION_SHOTS.md](ACTION_SHOTS.md).

[Preparation settings](configs/preparation.yaml) · [CycleGAN settings](configs/cyclegan.yaml) ·
[Diffusion settings](configs/diffusion.yaml) · [Original requirements](../AGENTS.md)
