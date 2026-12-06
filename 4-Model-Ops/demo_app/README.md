# Demo app: both problems in one local web page

A small Gradio app for the presentation, with one tab per problem.

| Tab | What it shows | Live or pre-made |
|---|---|---|
| **1 · Will this shot go in?** | Pick any of the 505 shots: the clip, what actually happened, and the held-out chance of a goal from our video model, from shot location alone, and from StatsBomb xG. Or upload a clip and run the deployed video model on it. | Dataset shots: saved held-out predictions. Uploads: the live model in `../shot_goal_service` |
| **2 · Soccer → anime** | The held-out comparison table (55 frames, 19 unseen clips), then any action clip as a four-panel video (original, CycleGAN, anime model, anime model + LoRA) with that clip's scores and still frames | Pre-rendered (the models need a GPU) |

## Run

```
cd 4-Model-Ops/demo_app
pip install -r requirements.txt
python app.py              # opens http://127.0.0.1:7860
```

## Data it needs on your computer

Clips and style-transfer outputs are not in GitHub (they are large and contain FIFA footage). The app still starts
without them: tab 1 shows the numbers without the video, and tab 2 shows the overall table and a message.

| What | Copy from the team Drive | How the app finds it |
|---|---|---|
| Shot clips and `labels.csv` | `1. Data/preliminary_training` | `SHOTS_DATA_DIR`, or `Raw_Data/preliminary_training` at the repo root |
| Style-transfer results (`videos/`, `review/`, `per_clip_metrics.csv`) | `1. Data/action_shots/action_shots/evaluation/part_1` | `ANIME_RESULTS_DIR`, or `Raw_Data/action_shots_eval/part_1` at the repo root |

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
