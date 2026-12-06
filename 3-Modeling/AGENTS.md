# Spec: Soccer Broadcast → Modern Sports Anime Video Style Transfer

**Audience:** coding agent. **Owner:** k.wang (data science master's student). **Purpose:** learning plus a working prototype for personal/research use.

---

## 0. Context and ground rules for the agent

**Goal.** Take short World Cup broadcast clips and re-render them so they look like a modern sports anime (Blue Lock / Ao Ashi aesthetic). The output should have clean linework, cel shading, and anime color palettes. Player motion, positions, ball, and camera movement must stay the same as the source.

**Two tracks get built and compared:**

- **Track A (CycleGAN):** an unpaired GAN. First a per-frame baseline, then a temporal version with temporal self-attention in the generator, a temporal discriminator, and an optical-flow consistency loss.
- **Track B (Diffusers):** an anime base model with a style LoRA and ControlNet. First per-frame, then AnimateDiff, whose motion module *is* temporal attention inserted into the UNet. An optional stretch stage uses a native video diffusion model (Wan).

**Ground rules:**

1. **Do not download or scrape copyrighted video** (FIFA broadcasts, anime episodes). The owner puts source media in `data/raw/`. You may download open model weights and open-source code.
   **Owner-authorized exception (2026-12-06):** download the exact Part 1 URLs/windows in
   `style-transfer/manual_youtube_clips.md` into `RawData/action_shots`, upload those selected
   segments to the project Volume, and evaluate them. This instruction authorizes the listed
   sources for this task; the resulting post-shot footage is for style transfer, not goal prediction.
2. Trained models and outputs are private and for research only. Don't push weights or derived frames to any public hub.
3. **Work phase by phase in order.** At the end of each phase, update `PROGRESS.md` with what was done, metrics, sample outputs, problems, and the projected time/compute for the next phase. Then **stop and wait for the owner's go-ahead** before any training run expected to take more than 2 hours.
4. Before a long run, benchmark the first ~500 iterations and report it/s and projected wall-clock time.
5. Library APIs change. **In Phase 0, check that every pipeline/class named in this spec exists in the installed version.** If one has been renamed or removed, record the replacement in `PROGRESS.md` and don't silently substitute it.
6. Fix seeds and log every run's config to MLflow plus a saved YAML. Record training losses, evaluation metrics, benchmark throughput, peak GPU memory, sample outputs, and checkpoint references in the corresponding track's experiment. Git commit at the end of each phase.

---

## 1. Hardware plan

| GPU | VRAM | Notes | Assignment |
|---|---|---|---|
| H100 A | 80 GB | Hopper sm_90, bf16 support | Track A (CycleGAN image baseline and temporal training) |
| H100 B | 80 GB | Hopper sm_90, bf16 support | Track B (diffusion inference, style LoRA training, AnimateDiff, and optional Wan) |

Run the two tracks **at the same time, one H100 per track**, using independent single-GPU processes and separate MLflow experiments. Each Databricks notebook/job receives one GPU and uses `cuda:0` within its own runtime. If both GPUs share a host, set a different `CUDA_VISIBLE_DEVICES` value for each process so each process sees its assigned GPU as `cuda:0`. Record the actual GPU model, VRAM, CUDA build, and device capability for each track in Phase 0.

---

## 2. Inputs, outputs, and working formats

### 2.1 Input (what the pipeline accepts)

- **Container/codec:** `.mp4`, `.mov`, or `.mkv`; H.264 or H.265; SDR.
- **Resolution:** 720p–1080p. Downscale 4K on ingest.
- **Frame rate:** 25, 50, or 59.94 fps (broadcast). Handle all of them.
- **Length:** clips of 3–15 s. Longer inputs are split automatically at scene cuts (PySceneDetect `ContentDetector`). **Every model processes one shot at a time,** because temporal models break across hard cuts.
- **Audio:** pass it through untouched and remux it at the end.

### 2.2 Working formats (internal)

| Stage | Working resolution | Frame rate |
|---|---|---|
| CycleGAN train | frames resized to 960×540, random 360×360 crops | n/a (image) / `temporal_fps` for clips |
| CycleGAN inference | 960×540 full frame (fully convolutional) | `temporal_fps` |
| SD1.5 per-frame + AnimateDiff | 768×448 (fallback 640×384). Both dimensions are multiples of 64 so the UNet down/up path is clean; resize back to 16:9 at the end | `temporal_fps` |
| Wan (stretch) | 832×480 | the model's native fps (check) |

- `temporal_fps` is a global config value, **default 12**. Anime is usually animated "on twos" (12 unique drawings per second at 24 fps playback). Sampling the real footage at about 12 fps (every 2nd frame of 25 fps, every 4th of 50 fps) matches anime motion statistics, fits AnimateDiff's training regime, and keeps the temporal discriminator from learning "frame rate" as a domain cue.
- Extract frames with ffmpeg to lossless PNG. Keep a `manifest.json` per clip with source fps, timestamps, and scene index.

### 2.3 Output

- `.mp4`, H.264, `yuv420p`, CRF 18, original audio remuxed.
- Frame-rate modes (config `output_fps_mode`):
  - `twos` (default): each 12 fps frame shown twice, giving 24 fps playback.
  - `native12`.
  - `match_source`: frame interpolation back to the source fps (RIFE). This is optional, and it makes the result look less like anime.
- Upscale back to 1080p (config flag). Default is Lanczos; optionally use Real-ESRGAN's anime model (`RealESRGAN_x4plus_anime_6B`).
- Also write: a side-by-side `input | output` comparison mp4, a contact sheet of 16 frames, and `metrics.json` (see Phase 2).

### 2.4 Broadcast overlays

Broadcast footage has a score bug, a clock, sometimes a sponsor ticker, and replay wipes.

- Detect static overlays per clip: low temporal variance plus edge density in fixed regions. Build a mask.
- Default behavior: **stylize the frame with the overlay masked out** (inpaint the region with OpenCV Telea for model input), then **composite the original overlay back on top** at the end.
- Drop replay-wipe transition frames (short, logo-heavy shots) during data prep.

---

## 3. Data requirements

### 3.1 Domain A: real soccer (owner supplies)

- **Location:** `data/raw/real/` (World Cup clips).
- **Optional extra training volume:** the owner may add SoccerNet broadcast videos (research licence, obtained by the owner) to `data/raw/real_soccernet/`. Use them for training only; evaluation stays on World Cup clips.
- **Diversity targets:** at least 100 distinct clips from at least 15 matches. Vary kit colors, stadiums, day/night, and rain. Weather and lighting diversity matters more than raw count.
- **Volume:**
  - CycleGAN image stage: **3k–6k frames**, sampled at ≤1 fps per clip to avoid near-duplicates.
  - Temporal stage: **1k–3k clips** of T=5 consecutive frames at `temporal_fps`.
  - **The diffusion track needs no real-domain training data.** Real clips are only used for evaluation and inference. Flag this in the report as a key practical difference between the tracks.
- **Remove:** studio/commentator shots, ads, replay wipes, graphics-only frames.

### 3.2 Domain B: modern sports anime (owner supplies)

- **Location:** `data/raw/anime/`, one subfolder per series.
- **Recommended sources:**
  - **Ao Ashi.** Grounded, tactical, lots of wide pitch shots. It's the closest match to broadcast camera framing, so it should be the primary source.
  - **Blue Lock** (seasons plus film). This is the target aesthetic, but it has many abstract "ego" effect shots and some 3DCG sequences, so filter heavily.
  - Optional: *Days*, *Giant Killing*. Keep extra series under ~30% of Domain B so the style stays coherent.
- **Volume:**
  - CycleGAN image stage: **3k–6k frames**.
  - Temporal stage: **1k–3k clips** of T=5 at `temporal_fps`.
  - Style LoRA (Track B): **150–300 hand-curated stills**. Prefer quality over quantity.
  - Wan style LoRA (stretch): **50–150 clips** of 2–5 s.
- **Cleaning pipeline** (put it in `data_prep/anime.py`):
  1. Split with PySceneDetect. Drop OP/ED, recaps, eyecatches, previews, and credits. Detect these by episode timestamp ranges in a per-series config the owner fills in, plus a CLIP "not soccer" filter.
  2. **Subtitles:** prefer subtitle-free sources. Otherwise run an OCR filter (easyocr) on the bottom 20% of the frame and drop frames that contain text.
  3. **Held-frame dedupe for stills:** perceptual hash (`imagehash.phash`, Hamming distance ≤ 4 means duplicate). Don't dedupe inside temporal clips; holds are part of the anime motion.
  4. Drop abstract or effect shots with CLIP zero-shot ("abstract glowing effect", "chess pieces", "dark void with silhouette") and spot-check them manually.

### 3.3 Shot-type balancing (critical for CycleGAN)

CycleGAN matches *distributions*. If Domain B is mostly face close-ups and Domain A is mostly wide pitch shots, the generator will hallucinate faces or fail. So:

- Label every frame in both domains with a CLIP zero-shot classifier (open_clip ViT-L/14). Use these classes: `wide aerial shot of a soccer pitch`, `medium shot of soccer players running`, `close-up of a soccer player`, `stadium crowd`, `other`.
- Resample **both** domains to the same mix. Target: ~45% wide / 35% medium / 15% close-up / 5% crowd, with `other` dropped.
- Save the label histograms per domain to `PROGRESS.md`.
- Use the same labels to stratify the eval set and report metrics per shot type.

### 3.4 Splits

- **Eval set:** 20 World Cup clips, 3–6 s each, stratified by shot type, from matches **not used in training**. Freeze it in Phase 1 and never train on it.
- **Anime held-out set:** 1k frames from episodes not used in training. It's used as the reference distribution for the style metrics.

---

## 4. Repository layout

```
soccer2anime/
  configs/                # YAML per phase; global.yaml holds temporal_fps, resolutions, paths
  data_prep/              # ingest.py, scenes.py, overlays.py, anime.py, balance.py, flows.py
  eval/                   # metrics.py, compare_video.py, contact_sheet.py
  track_a_cyclegan/
    vendor/               # bundled pinned upstream network code, provenance, and license
    temporal/             # models, losses, dataset, train.py for the temporal variant
  track_b_diffusers/
    lora/                 # captioning + LoRA training
    image_pipeline.py     # per-frame ControlNet img2img
    video_animatediff.py
    video_wan.py          # stretch
  stylize.py              # unified CLI (Phase 8)
  PROGRESS.md
```

---

## 5. Order of operations

### Phase 0: Environment and verification

1. Create separate conda/uv envs per track if the dependency pins conflict. Use Python 3.11 and a CUDA-enabled PyTorch build compatible with the H100 (sm_90) and the runtime's NVIDIA driver. Record exact PyTorch, CUDA, and driver versions.
2. Install: `diffusers`, `transformers`, `accelerate`, `peft`, `controlnet_aux`, `opencv-python`, `scenedetect`, `open_clip_torch`, `imagehash`, `easyocr`, `clean-fid`, `lpips`, `ultralytics` (pose), `ffmpeg` (system).
3. **Check that these exist in the installed diffusers** and record their exact names and versions in `PROGRESS.md`: `StableDiffusionControlNetImg2ImgPipeline`, `MultiControlNetModel`, `MotionAdapter`, `AnimateDiffVideoToVideoControlNetPipeline` (fallbacks: `AnimateDiffVideoToVideoPipeline`, `AnimateDiffControlNetPipeline`), the FreeNoise long-video support on AnimateDiff (`enable_free_noise` or equivalent), and the Wan pipelines (`WanVideoToVideoPipeline`, `WanVACEPipeline` or their successors).
4. Verify `torch.cuda.get_device_capability()` and a test matmul on each assigned H100. Run one CycleGAN forward/backward pass on H100 A and load the SD1.5 checkpoint and generate one image on H100 B. Log each smoke test to its track's MLflow experiment.

**Done when:** both GPUs pass the smoke tests and the API verification table is in `PROGRESS.md`.

### Phase 1: Data pipeline (shared by both tracks)

1. `ingest.py`: probe input with ffprobe, normalize to 1080p max, split scenes, write per-shot folders and manifests.
2. `overlays.py`: detect static overlay masks per shot and save them as PNG masks.
3. `anime.py`: run the cleaning pipeline from §3.2.
4. `balance.py`: run CLIP shot-type labelling and resampling from §3.3. Write `trainA/ trainB/ testA/ testB/` in the CycleGAN repo layout, plus clip-level folders for the temporal stage.
5. `flows.py`: precompute **RAFT** optical flow (`torchvision.models.optical_flow.raft_large`) between consecutive frames of every *real* temporal clip at the working resolution. Compute both forward and backward flow. Also compute an occlusion mask by forward-backward consistency: a pixel is valid if `|f_fw + warp(f_bw)| < 0.01·(|f_fw|²+|warp(f_bw)|²) + 0.5`. Store fp16 `.npz`.
6. Freeze the eval set and the anime held-out set (§3.4).

**Done when:** dataset stats (counts and shot-type histograms per domain), 5 random sample grids per domain, and overlay-mask examples are in `PROGRESS.md`.

### Phase 2: Evaluation harness (build before any model)

Implement `eval/metrics.py`. It runs on a folder of output clips plus the matching inputs.

| Axis | Metric | Notes |
|---|---|---|
| Style | **KID** (clean-fid) of output frames vs. the anime held-out set; also KID with CLIP features | Use KID rather than FID because the sets are small |
| Content | **Pose PCK@0.1**: run YOLOv8-pose (or RTMPose) on input and output, match people by IoU, report the fraction of keypoints within 10% of bbox size | Measures whether the players are still where they were |
| Content | DINOv2 patch-feature cosine similarity, input vs. output | Measures global structure preservation |
| Temporal | **Warping error**: warp output frame t to t+1 using the *input's* RAFT flow, masked L1 vs. output t+1. Report it next to the input's own warping error | Lower is more stable; flicker shows up here |
| Visual | side-by-side mp4 + contact sheet | Human review |

Resize all outputs to 960×540 before computing metrics so methods with different working resolutions are compared on the same grid and the same flow fields. Report every metric overall and per shot type. Sanity-check the harness with an identity "model" (output = input) and a simple cartoon filter (OpenCV bilateral + edge overlay) as baselines.

**Done when:** baseline numbers for identity and the cartoon filter are in `PROGRESS.md`.

### Phase 3: Track A, CycleGAN image baseline (H100 A)

1. Bundle and pin the network definitions from `junyanz/pytorch-CycleGAN-and-pix2pix`, retaining
   the source revision, hashes, and license. Training must not clone a Git repository. Compatible
   generator safetensors can optionally be initialized from Hugging Face; random initialization
   remains the default when no compatible checkpoint is selected.
2. Train with:
   `--model cycle_gan --netG resnet_9blocks --netD basic (70×70 PatchGAN) --gan_mode lsgan --preprocess scale_width_and_crop --load_size 960 --crop_size 360 --lambda_A 10 --lambda_B 10 --lambda_identity 0.5 --pool_size 50 --batch_size 1 --n_epochs 100 --n_epochs_decay 100`
   Benchmark first (rule 4) and propose fewer epochs if the projection is over ~36 h.
3. Every 10 epochs, save checkpoints plus fixed-sample grids (the same 16 eval frames each time).
4. Run inference frame by frame on the eval set at 960×540 and compute all Phase 2 metrics. **Expect high flicker. This is the baseline the temporal phase has to beat.**
5. Optional but recommended: also train **CUT** (`taesungp/contrastive-unpaired-translation`, `--CUT_mode CUT`) on the same data as a second image baseline, and compare the two.
6. Run a λ sweep on a short schedule: `lambda_A/B ∈ {5, 10}`, `lambda_identity ∈ {0, 0.5}`. Report how each setting trades style KID against pose PCK.

**Done when:** metrics and grids for the best setting are in `PROGRESS.md`, along with a note on the failure modes you saw (small players, ball disappearing, kit colors shifting).

### Phase 4: Track A, temporal CycleGAN (H100 A)

Build in `track_a_cyclegan/temporal/`. **Initialize from the Phase 3 weights.**

**4.1 Generator `G_T` (and `F_T`, symmetric).**
- Input: `(B, T, 3, H, W)`, T=5, at `temporal_fps`.
- Apply the per-frame encoder (Phase 3 weights, shared across frames) to get bottleneck features `(B, T, 256, H/4, W/4)`.
- 9 residual blocks (Phase 3 weights) with a **TemporalAttention block inserted after blocks 3, 6, and 9.**
  - Reshape to `(B·h·w, T, C)`. Then: LayerNorm → add a learned temporal position embedding → MultiheadAttention (8 heads, C=256) → output projection **zero-initialized** → residual add → reshape back.
  - Zero init means `G_T` starts out exactly equal to the Phase 3 generator. This is the same trick AnimateDiff uses for its motion modules.
- The per-frame decoder (Phase 3 weights) outputs all T frames.

**4.2 Discriminators.**
- Keep the Phase 3 2D PatchGANs `D_X`, `D_Y`, applied per frame (the spatial style critic).
- Add **temporal discriminators** `D_TX`, `D_TY`: a 3D-conv PatchGAN on `(3, T, H, W)` stacks. Kernel (3,4,4), 3 layers, spectral norm, LSGAN loss. They're trained on real anime clips and real soccer clips respectively, and judge whether the *motion* looks like that domain.

**4.3 Losses** (all on clips):
```
L = L_GAN2D(G_T,D_Y) + L_GAN2D(F_T,D_X)
  + λ_T  [L_GAN3D(G_T,D_TY) + L_GAN3D(F_T,D_TX)]        λ_T  = 0.5
  + λ_cyc [‖F_T(G_T(x)) − x‖₁ + ‖G_T(F_T(y)) − y‖₁]      λ_cyc = 10
  + λ_id  [‖G_T(y) − y‖₁ + ‖F_T(x) − x‖₁]                λ_id  = 5   (0.5·λ_cyc, matching the repo convention)
  + λ_flow · L_flow                                       λ_flow = 5 (sweep {2, 5, 10})
```
`L_flow` is defined on the real→anime direction only, using precomputed RAFT flow from the **real input** clip:
`L_flow = mean_t [ M_t ⊙ | warp(G_T(x)_t, flow_{t→t+1}) − G_T(x)_{t+1} | ]`, where `M_t` is the occlusion mask. Crop the flow and mask with the same random crop as the frames, and scale flow vectors when resizing.

Don't compute flow on anime clips for this loss. Flow on flat-shaded, held frames is unreliable.

**4.4 Training schedule.**
1. Warm-up, ~5k iters: freeze everything except the TemporalAttention blocks and `D_T*`. LR 2e-4.
2. Joint: unfreeze everything, LR 1e-4 with linear decay. Batch = 1 clip (T=5) at 256×256 crops. Raise to 360 if memory and throughput allow, after benchmarking.
3. Optional ablation: λ_flow only (no temporal attention) vs. temporal attention only vs. both. This answers "what does temporal attention buy over just a flow loss?"

**4.5 Inference on long shots.** Sliding window of T=5 with stride 3. In overlapping frames, linearly cross-fade the outputs.

**Done when:** warping error is clearly below the Phase 3 baseline, pose PCK hasn't dropped by more than ~5 points, and the style KID is reported. Include the ablation table if you ran it.

### Phase 5: Track B, per-frame diffusion baseline (H100 B)

**5.1 Base model.** Use an **SD1.5-family anime checkpoint**, because the AnimateDiff motion modules and the ControlNet v1.1 ecosystem are most mature on SD1.5. Pick a well-known anime fine-tune on the Hugging Face Hub, confirm its licence allows research use, and record the choice. Optionally note an SDXL path (e.g., an Animagine XL–class model plus the SDXL AnimateDiff motion adapter) as future work, not required.

**5.2 Style LoRA.**
1. Curate 150–300 anime stills (§3.2). Spread across many characters so the LoRA learns *style*,
   not specific characters. Record the actual shot-type distribution. **There is no enforced
   close-up cap or quota in benchmark or full training**, per the owner's updated instruction.
   Prefer coverage representative of the intended use; shot-type filtering is an explicit
   experiment choice and does not automatically redefine the held-out evaluation set.
   The owner may explicitly elect to train on the existing unreviewed candidate manifest instead;
   expose `allow_unreviewed_data=true`, retain caption validation, and log `reviewed_data=false`
   with the exact training manifest. Do not mark candidates approved to bypass curation. The owner
   selected this option for the first continuation from the 500-step LoRA pilot.
2. Caption with a tagger (a WD14-style anime tagger or a VLM). Prepend the trigger token `s2a_style`. **Caption content** (soccer player, ball, pitch, stadium, running, kit colors). **Don't caption style attributes** (lineart, cel shading, anime), so the style binds to the trigger token.
3. Train with diffusers' `train_text_to_image_lora.py` (or kohya `sd-scripts`): rank 32, LR 1e-4, 512–768 px with aspect bucketing, ~3k steps, checkpoint every 500. Pick the checkpoint by visual grid plus KID on a fixed prompt set.

**5.3 Per-frame pipeline** (`image_pipeline.py`): `StableDiffusionControlNetImg2ImgPipeline` with `MultiControlNetModel`, at 768×448 (§2.2), with overlay regions inpainted first (§2.4).
- ControlNets (SD1.5 v1.1):
  - **lineart_anime** (`lllyasviel/control_v11p_sd15s2_lineart_anime`), preprocessor from `controlnet_aux`
  - **depth** (`control_v11f1p_sd15_depth`), using Depth Anything V2 maps
  - **openpose** (`control_v11p_sd15_openpose`), using DWPose
- Prompt: `"s2a_style, anime screencap, soccer match, players in {kit colors}, stadium, dynamic"`. Optionally auto-fill kit colors from a k-means on player crops. Negative: `"photo, realistic, 3d render, blurry, deformed, extra limbs, text, watermark"`.
- Sweep on the eval frames: `strength ∈ {0.35, 0.5, 0.65, 0.75}` × `controlnet_conditioning_scale` (per net, e.g. lineart {0.6, 1.0}, depth {0.4, 0.8}, pose {0.5, 1.0}). Fixed seed. Report style KID vs. pose PCK for each and pick a default.
- **Small-player refinement (optional):** detect players (YOLOv8), crop with padding, upscale to 512, stylize at lower strength, and feather-composite back. Do the same as ADetailer, but only for wide shots.

**Done when:** sweep results plus the chosen defaults are in `PROGRESS.md`. Per-frame video output will flicker badly, which is expected.

### Phase 6: Track B, AnimateDiff video-to-video (H100 B)

This is where temporal attention enters the diffusion track. `MotionAdapter` injects temporal self-attention layers after the UNet's spatial blocks. Those layers were trained on video while the image weights stayed frozen, so the base model and the Phase 5 LoRA carry over unchanged.

1. Load the SD1.5 anime checkpoint, `MotionAdapter` (`guoyww/animatediff-motion-adapter-v1-5-3`, or v1-5-2 if v3 works worse), and the Phase 5 LoRA.
2. Pipeline: `AnimateDiffVideoToVideoControlNetPipeline` with the same ControlNets as Phase 5. If that class isn't available, use whichever fallback you recorded in Phase 0, and say what control is lost.
3. Use a 16-frame context at `temporal_fps`. For longer shots, enable **FreeNoise** context windows (context length 16, stride 4) or implement overlapping windows with latent blending.
4. Resolution 768×448 (fallback 640×384). bf16, `enable_vae_slicing()`.
5. Re-sweep `strength` and the ControlNet scales (the best values usually shift once motion modules are in). Also try with and without each ControlNet. Lineart + depth is often enough, and pose can over-constrain crowded shots.
6. Optional post: a light temporal median/deflicker on the chroma channels only.

**Done when:** warping error is below Phase 5 per-frame and comparable to or better than Phase 4. Style KID and pose PCK are reported, and side-by-sides are rendered for all 20 eval clips.

### Phase 7 (stretch): native video diffusion with Wan (H100 B)

Wan is a video DiT with full spatiotemporal attention, so no temporal module needs to be added.

1. Use the newest Wan release supported in the installed diffusers. Prefer the **VACE** variant, which takes control videos (depth/pose/edges) plus a reference image. Otherwise use plain video-to-video.
2. Condition on the same depth and pose videos from Phase 6. Optionally pass a single anime reference frame as the style/reference image.
3. Train a Wan style LoRA on 50–150 anime clips (§3.2) using a Wan-compatible LoRA trainer (check what's currently maintained, e.g. musubi-tuner or DiffSynth-Studio). Record the choice.
4. Run at 832×480 with the model's native frame count and fps, and use CPU offload if memory runs short. Benchmark before running all 20 clips.

**Done when:** Phase 2 metrics are reported next to Phases 3–6.

### Phase 8: Unified CLI and final report

1. `stylize.py --method {cyclegan, cyclegan_t, cut, sd_frame, animatediff, wan} --input clip.mp4 --output out.mp4 [--output_fps_mode twos] [--upscale] [--keep_overlay]`. It does ingest → scene split → overlay mask → stylize per shot → composite → re-encode → audio remux → write metrics.
2. `REPORT.md` should contain:
   - one metrics table (rows: methods; columns: style KID, CLIP-KID, pose PCK, DINO sim, warping error, sec/frame, VRAM peak), broken down by shot type;
   - a 4-up comparison video of the same clip (input | CycleGAN-T | AnimateDiff | Wan);
   - a short write-up of which loss/conditioning choices mattered most, with reference to the λ, strength, and ablation sweeps;
   - known failure cases with frame examples.

---

## 6. Known risks to watch (report on each)

- **Tiny players and the ball in wide shots.** Both tracks tend to smear them. Watch per-shot-type PCK. The small-player refinement in Phase 5 and higher-res crops in Phase 3/4 are the mitigations.
- **Kit and team-color drift.** Diffusion may recolor kits toward the anime's palettes. Add the kit colors to the prompt. For CycleGAN, the identity loss helps.
- **CycleGAN steganography.** The cycle loss can be satisfied by hiding information in imperceptible noise. If cycle loss is very low but outputs look under-translated, report it and try adding small Gaussian noise to G's output before F.
- **Anime CG and effect shots leaking into Domain B.** Re-check the filter if outputs gain glowing eyes or CG-looking crowds.
- **Frame-rate mismatch.** Make sure every stage reads `temporal_fps` from `global.yaml`. A mismatch between training and inference motion scale degrades the temporal models without any obvious error.
