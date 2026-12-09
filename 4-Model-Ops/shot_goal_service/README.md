# Goal prediction service

This service wraps the final **video-only mean-pool + logistic-regression** model.
A frozen EfficientNet-B0 extracts frame features; the saved classifier returns a
goal probability. Its match-held-out ROC-AUC is about **0.55**, so this is an
exploratory demo. Dataset clips can score optimistically because the deployed
classifier was fitted on all 505 examples.

## Run

Use the [combined demo](../demo_app/README.md) for both tasks, or run this standalone
service from this directory:

```bash
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:7860**. Upload a roughly 13-second clip whose shot is at
second 10. The sampler only reads frames at 4.0–8.5 seconds. Other clip layouts do
not match the model's training setup. The first prediction downloads the
ImageNet EfficientNet-B0 weights if they are not cached.

| File | Purpose |
|---|---|
| `predictor.py` | `GoalPredictor().predict(clip_path)` returns probability, base rate and relative probability |
| `model/shot_goal_model.joblib` | Included final fitted classifier |
| `model/model_card.json` | Training and model metadata |
| `train_final.py` | Optional retraining; needs labels and cached/recomputed features |
| `_paths.py` | Resolves the sibling modeling package; override with `SHOTS_PROJECT_DIR` if needed |

Retraining uses `SHOTS_DATA_DIR` for the folder containing `labels.csv` and
`clips/`. Evaluation numbers come from held-out predictions in the
[modeling project](../../3-Modeling/shot-classification/README.md), not predictions
from the final all-data classifier.

For Docker, build from the repository root:

```bash
docker build -f 4-Model-Ops/shot_goal_service/Dockerfile -t shot-goal .
docker run -p 7860:7860 shot-goal
```

The image downloads the backbone during build and bundles the saved classifier
and required project code. Run either this service or the combined demo on port
7860, or choose another port for the combined app.
