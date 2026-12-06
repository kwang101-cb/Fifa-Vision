# Shot goal predictor: deployment (Problem 1)

Upload a 13 s shot clip, get a goal probability. This wraps the video-only **mean-pool + logistic regression**
model from `3-Modeling/shot-classification` (frozen EfficientNet-B0 features). In the Google Drive copy that
folder is called `3. Modeling`; `_paths.py` finds either one.

**Read this first:** the model is close to chance (cross-validated ROC-AUC about 0.55). This is a working
pipeline and demo, not a model to rely on. Training clips will score optimistically because the model has seen them.

| File | What it does |
|---|---|
| `train_final.py` | Trains on all 505 clips (C chosen by match-grouped CV) and saves `model/shot_goal_model.joblib` + `model/model_card.json` |
| `predictor.py` | `GoalPredictor().predict(clip_path)` -> `{goal_probability, base_rate, relative_to_base_rate}` |
| `app.py` | Gradio web demo (`python app.py`, opens at http://127.0.0.1:7860) |
| `_paths.py` | Lets this folder import the `shots` package from `3-Modeling/shot-classification` (or `3. Modeling` on Drive) |

## Run

```
pip install -r requirements.txt
python train_final.py     # only needed to retrain; the saved model is already in model/
python app.py
```

`app.py` and `predictor.py` need only the saved model and a clip. `train_final.py` also needs `labels.csv`
(not in the repository): set `SHOTS_DATA_DIR` to the `preliminary_training` folder that contains it.

Use from code:

```python
from predictor import GoalPredictor
GoalPredictor().predict("path/to/clip.mp4")
```

## Guarantees and limits

- **No leakage:** only frames from 4.0 to 8.5 s of the clip are decoded (shot time minus 1.5 s). This reuses the
  exact sampler from `3-Modeling/shot-classification/notebooks/00_extract_features.py`, and cannot be changed by
  the caller.
- **Input format:** clips like the training data (about 13 s, shot at 10.0 s). Other formats will give meaningless output.
- Features computed here match the cached training features (max difference about 2e-6).
- Trained on 19 mostly-knockout World Cup 2018/2022 matches (71 goals); do not expect it to generalize.
- Needs the modeling folder in place (it imports `shots/` and the feature extractor).
- CPU inference takes a few seconds per clip.

## Docker

Build from the repository root (the folder that contains `3-Modeling` and `4-Model-Ops`):

```
docker build -f 4-Model-Ops/shot_goal_service/Dockerfile -t shot-goal .
docker run -p 7860:7860 shot-goal
```

On the Google Drive copy, build from the `FinalProject` folder and use the Drive folder names
(`3. Modeling`, `4. Model Ops`) in the Dockerfile's `COPY` lines.

Then open http://localhost:7860. The image bundles the saved model, the `shots` code and the EfficientNet-B0
weights. If your folders are laid out differently, set `SHOTS_PROJECT_DIR` to the folder that holds `shots/`,
`configs/` and `notebooks/`.
