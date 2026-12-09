# Local demo: goal prediction and soccer-to-anime

One Gradio app presents both project tasks at **http://127.0.0.1:7860**.

## Run

Use Python 3.11, from this directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
python app.py
```

On Windows, activate with `.venv\Scripts\activate`. `requirements.lock.txt`
records the tested runtime and includes the official Hugging Face Hub 0.36.0
source release, which some package mirrors omit. `requirements.txt` gives the
shorter dependency list.

## Tab 1: will this shot go in?

Choose a dataset shot to see its saved prediction from a model that never saw
that match. Upload a roughly 13-second clip with the shot at second 10 to run the
saved video-only mean-pool/logistic-regression model. It uses frames from
4.0–8.5 seconds only. The first upload may download the ImageNet EfficientNet-B0
backbone. Its held-out ROC-AUC is about 0.55; predictions are exploratory.

Set `SHOTS_DATA_DIR` to the folder containing `labels.csv` and `clips/` to play
dataset videos. The default is `Raw_Data/preliminary_training` at the repo root.
Saved numbers display without the raw clips. See the
[modeling README](../../3-Modeling/shot-classification/README.md) for results.

## Tab 2: soccer → anime

Upload an image or video and choose final **CycleGAN**, final **diffusion + LoRA**,
or the diffusion base comparison. Both trained weight files are included under
[`model_artifacts`](../../3-Modeling/style-transfer/model_artifacts/README.md).
Diffusion also needs its separately downloaded 5.673 GB base:

```bash
# From this directory, after installing dependencies:
.venv/bin/python ../../3-Modeling/style-transfer/export_model_artifacts.py --base-only
```

Start with an image. Video defaults to a two-second/four-unique-fps preview, with
up to six seconds allowed. Choose 12 unique fps for 24 fps playback. Each image
is generated independently, so motion can flicker. Available audio and detected
broadcast overlays are retained. Diffusion's controls adjust strength, denoising
steps, prompt guidance and LoRA weight; CycleGAN uses its learned generator directly.

Device choice is CUDA → Apple MPS → CPU. Only one model family stays loaded at a
time. On the tested MPS laptop, images took about 1 second for CycleGAN and
18 seconds for diffusion, plus first-load time. After downloading the base,
style-transfer inference runs offline. Outputs, comparisons and timing/settings
JSON are saved locally under ignored `outputs/<request-id>/` directories.

Saved four-panel examples are optional: put `videos/`, `review/` and
`per_clip_metrics.csv` under `RawData/action_shots/evaluation/part_1/`, or set
`ANIME_RESULTS_DIR`. The 35 selected action clips are diagnostic examples and may
overlap training events. The main held-out benchmark is read from
`3-Modeling/style-transfer/results/heldout_metrics.csv`.

## Optional settings

| Variable | Purpose |
|---|---|
| `STYLE_TRANSFER_DEVICE` | `auto` (default), `cuda:0`, `mps` or `cpu` |
| `STYLE_TRANSFER_ARTIFACTS_DIR` | Alternate absolute path to `model_artifacts/` |
| `DEMO_APP_PORT` | Alternate port, e.g. `7861` |
| `SHOTS_DATA_DIR` | Folder containing goal labels and source clips |
| `ANIME_RESULTS_DIR` | Folder containing saved action comparisons |

The app binds to localhost with public sharing disabled. Full methods, metrics
and limitations are in the [style-transfer README](../../3-Modeling/style-transfer/README.md).
