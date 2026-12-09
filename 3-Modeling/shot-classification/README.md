# Goal prediction from video

Given broadcast video before a shot, predict the probability of a goal. We use
**505 World Cup 2018/2022 clips from 19 matches**, including **71 goals**. Each
13-second clip has the shot at second 10. Only pixels from **4.0–8.5 seconds** enter
the video models; post-shot footage and outcome metadata are excluded.

## Models and evaluation

A frozen ImageNet EfficientNet-B0 converts 16 sampled frames into 1,280-dimensional
features. We compare an LSTM over frames with mean-pooling followed by logistic
regression. Evaluation uses five folds grouped by match, with ROC-AUC, average
precision, F1, Brier score and match-level bootstrap intervals. Shootout kicks
are excluded.

Geometry-only, hybrid and StatsBomb xG results are separate comparison analyses;
they are not the pixel-only deployed model. Structured outcome fields, xG and
post-shot information never enter the vision models.

| Model | Role | Pooled ROC-AUC | Average precision |
|---|---|---:|---:|
| Video LSTM | Video-only | 0.565 | 0.210 |
| Mean-pool + logistic regression | Video-only; deployed | 0.550 | 0.230 |
| Video + geometry logistic regression | Separate hybrid comparison | 0.688 | 0.390 |
| Geometry-only logistic regression | Reference | 0.706 | 0.457 |
| StatsBomb xG | Reference | 0.791 | 0.579 |

Video is close to chance. Shuffling frames does not hurt the LSTM, and video adds
no detectable improvement over geometry alone. Fine-tuning the final CNN blocks
also gave no detectable improvement. With 71 goals and mostly selected knockout
matches, intervals are wide and broad generalization is not established.

## Notebooks and files

Run the notebooks in order; saved outputs are included.

| File/folder | Purpose |
|---|---|
| `notebooks/00_extract_features.py` | Extract/cache the 16-frame EfficientNet features; skips existing clips |
| `notebooks/01_video_models.ipynb` | Train/evaluate the video models and shuffled-frame ablation |
| `notebooks/02_hybrid_geometry.ipynb` | Separate geometry and hybrid comparison experiments |
| `notebooks/03_results_summary.ipynb` | Display final tables and figures without retraining |
| `shots/` | Shared loaders, models, metrics, plots and names |
| `configs/shots.yaml` | Sampling, match folds, seeds and training settings |
| `features/efficientnet_b0/` | Cached per-clip `(16, 1280)` features retained for reproducibility |
| `results/`, `figures/` | Final predictions, evaluation tables and figures |
| `archive_finetune/` | Completed fine-tuning experiment and its negative result |
| `tests/test_contracts.py` | Input, temporal-window and split safeguards |

## Run

Use Python 3.11 and install `requirements.txt` in a virtual environment. Set
`SHOTS_DATA_DIR` to the separately supplied `preliminary_training` folder
containing `labels.csv` and `clips/`. Only this dataset is used; `all_event_clips`
is excluded. Then, from this directory:

```bash
pip install -r requirements.txt
python notebooks/00_extract_features.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_video_models.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_hybrid_geometry.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_results_summary.ipynb
python tests/test_contracts.py
```

Feature extraction is unnecessary when the supplied cache is present. Labels
are still needed to reproduce training. Source videos are FIFA footage; labels,
shot metadata and xG come from StatsBomb open data. Video/clock alignment is
approximate. The [combined demo](../../4-Model-Ops/demo_app/README.md) displays
held-out results and accepts new clips; the
[service](../../4-Model-Ops/shot_goal_service/README.md) contains the final classifier.
