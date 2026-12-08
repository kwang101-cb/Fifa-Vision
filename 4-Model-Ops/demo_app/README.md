# Demo app: both problems in one local web page

A small Gradio app for the presentation, with one tab per problem.

| Tab | What it shows | Live or pre-made |
|---|---|---|
| **1 · Will this shot go in?** | Pick any of the 505 shots: the clip, what actually happened, and the held-out chance of a goal from our video model, from shot location alone, and from StatsBomb xG. Or upload a clip and run the deployed video model on it. | Dataset shots: saved held-out predictions. Uploads: the live model in `../shot_goal_service` |
| **2 · Soccer → anime** | Upload an image or short video and choose final CycleGAN, final diffusion + LoRA, or the anime base. Also browse the held-out comparison table and saved four-panel action clips. | Live local inference plus saved comparisons |

## Run

```
cd 4-Model-Ops/demo_app
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py    # http://127.0.0.1:7860
```

`requirements.lock.txt` records the exact local runtime used for the completed
MPS tests. Install with `-r requirements.lock.txt` to reproduce it, including the
official source URL for the older Hugging Face client.

## Data it needs on your computer

Clips and style-transfer outputs are not in GitHub (they are large and contain FIFA footage). The app still starts
without them: tab 1 shows the numbers without the video, and tab 2 shows the overall table and a message.

| What | Copy from the team Drive | How the app finds it |
|---|---|---|
| Shot clips and `labels.csv` | `1. Data/preliminary_training` | `SHOTS_DATA_DIR`, or `Raw_Data/preliminary_training` at the repo root |
| Style-transfer results (`videos/`, `review/`, `per_clip_metrics.csv`) | `1. Data/action_shots/action_shots/evaluation/part_1` | `ANIME_RESULTS_DIR`, or `Raw_Data/action_shots_eval/part_1` at the repo root |

The downloaded `RawData/action_shots/evaluation/part_1` is also detected automatically.

## Live style transfer

The final trained weights are in
[`3-Modeling/style-transfer/model_artifacts`](../../3-Modeling/style-transfer/model_artifacts/README.md).
The directory includes native safetensors weights, the original CycleGAN training
checkpoint, the pinned diffusion base and offline tokenizer/configuration files,
requirements, and a byte-size/SHA-256 manifest. Large weights stay local and are
excluded from Git; clone the code and copy the artifact directory to share privately.
To re-download them from Databricks, run from the repository root:

```bash
4-Model-Ops/demo_app/.venv/bin/python \
  3-Modeling/style-transfer/export_model_artifacts.py --profile KWANG_FEVM
```

On this machine the package mirror omits the older Hugging Face client. If the
requirements installation reports that version missing, append the official
release URL to the `uv pip install` command:
`https://codeload.github.com/huggingface/huggingface_hub/tar.gz/refs/tags/v0.36.0`.

Open **2 · Soccer → anime → Try the trained models**. Start with an image and
CycleGAN. Select **Diffusion · final trained LoRA** for the trained anime model,
or the base option to see the same checkpoint without the adapter. A short-video
preview defaults to two seconds at four unique frames/second. Increase to 12 for
24 fps playback. Each unique frame is displayed twice; audio and detected
broadcast overlays are retained. Longer clips can be uploaded, but the selected
preview is limited to six seconds to keep laptop runs manageable.

Device selection is CUDA → Apple MPS → CPU. Override it with
`STYLE_TRANSFER_DEVICE=cpu` (or `mps` / `cuda:0`). Override artifact location with
`STYLE_TRANSFER_ARTIFACTS_DIR=/absolute/path/to/model_artifacts`, and the port with
`DEMO_APP_PORT=7861`. Models load lazily, with only one family resident at a time.
Diffusion uses float32 weights on MPS/CPU and bf16 autocast on compatible CUDA
devices. Inference reads local files; no Databricks session or Hugging Face token
is needed once the package is downloaded.

Image and video outputs, paired comparisons and timing/settings logs are saved
under `outputs/<request-id>/`. Live inference uses the existing per-frame
baselines; it can flicker and does not preserve all player/ball details. The
diffusion controls affect style strength, steps, prompt guidance and adapter
weight. They do not affect CycleGAN. Images are limited to 1,920 pixels on their
longest side for the preview; internal inference sizes remain 960×540 (CycleGAN)
and 768×448 (diffusion), with aspect ratio preserved through letterboxing.

`Raw_Data/` is already git-ignored. If you run the app from the Drive copy of the project (Google Drive for
desktop), both folders are found automatically.

Set the folders explicitly like this:

```
# macOS / Linux
export SHOTS_DATA_DIR="/path/to/1. Data/preliminary_training"
export ANIME_RESULTS_DIR="/path/to/part_1"
python app.py

# Windows PowerShell
$env:SHOTS_DATA_DIR="C:\path\to\1. Data\preliminary_training"
$env:ANIME_RESULTS_DIR="C:\path\to\part_1"
python app.py
```

## Where the numbers come from

- **Dataset shots** use the out-of-fold predictions in `3-Modeling/shot-classification/results/oof_all_models.csv`:
  each comes from a model that never saw that clip's match. The saved deployment model was trained on every clip,
  so it would score dataset clips too well; the app shows the held-out number instead, and warns if an uploaded
  file is a dataset clip.
- **Uploaded clips** go through `GoalPredictor` in `../shot_goal_service` (frames 4.0 to 8.5 s only). The first
  prediction downloads the EfficientNet-B0 weights once, so it needs internet.
- **The overall shot table** is read from `3-Modeling/shot-classification/results/hybrid_summary_table.csv`.
- **The overall anime table** is `heldout_benchmark.csv`, copied from the matched-input evaluation in
  `3-Modeling/style-transfer/EVALUATION.md`.
- **Per-clip anime scores, videos and stills** are read from the `part_1` folder. These hand-picked action clips
  are a diagnostic and may overlap the training footage; the app says so on screen.

## For the presentation

- Run it on a laptop and don't use `share=True`: the app shows FIFA footage and anime-style output, which should
  stay private.
- Load the app once before presenting so the model weights are cached, and keep a short screen recording as a
  backup.
