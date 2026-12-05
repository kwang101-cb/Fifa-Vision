# Shot goal prediction from video (Problem 1)

Binary video classification: given a 13 s broadcast clip of a World Cup shot (2018 and 2022), predict the
probability that the shot is a goal (`is_goal`). Models are evaluated with ROC-AUC, average precision, F1 and
Brier score, and benchmarked against StatsBomb expected goals (xG).

**Headline result:** video-only models are close to chance (pooled ROC-AUC about 0.55-0.57). Adding shot
geometry (distance, angle, shot type) raises AUC to 0.69, but geometry alone does as well, so the video adds
nothing measurable on top of it. Fine-tuning the CNN did not change this.

## Data and rules

| Item | Source |
|---|---|
| Video clips (505 clips, 1280x720, 30 fps, 13 s, shot at 10.0 s) | FIFA broadcast footage; not redistributed in this repo |
| Labels (`is_goal`), shot metadata, xG, freeze frames | StatsBomb open data |
| Clip timing alignment | Project team (synced to the broadcast clock, about +/-1 s) |

- **Model input is video pixels.** Structured columns are labels or metadata. The one exception is the clearly
  labelled geometry/context experiment in Part 2 of the main notebook.
- **No leakage.** Frames are taken only from 4.0 s to 8.5 s of the clip (shot time minus 1.5 s), because the
  broadcast often cuts to a celebration right after a goal. `outcome`, `on_target`, `end_x/y/z`, `xg` and
  `pass_recipient` are never model inputs (asserted in code).
- **Split by match.** 5-fold `GroupKFold` grouped by `match_id` (19 matches), so no match appears in both
  train and test. Penalty shootout kicks are excluded.
- **Class imbalance.** 71 of 505 clips (14.1%) are goals. Use ROC-AUC, average precision and F1, not accuracy.

## Folder contents

```
3-Modeling/shot-classification/
|-- README.md                  this file
|-- extract_features.py        step 1: cache frozen EfficientNet-B0 features for every clip
|-- modeling_shots.ipynb       step 2: all models, baselines, metrics and written findings
|-- features/efficientnet_b0/  cached features, one (16, 1280) .npy per clip (+ _meta.json)
|-- figures/                   figures and summary tables produced by modeling_shots.ipynb
`-- Archive/                   finished side experiment (fine-tuning); not needed for the main results
    |-- finetune_shots_colab.ipynb   Colab notebook (needs a GPU)
    |-- export_frozen_oof.py         exports frozen-model predictions for comparison
    |-- oof_frozen.csv               out-of-fold predictions of the frozen models
    |-- results_finetune/            fold-level results, comparison and paired-difference tables
    `-- figures_finetune/            charts from the Colab run
```

## Pipeline

1. **Extract features** (`extract_features.py`). 16 frames evenly spaced in [4.0, 8.5] s, resized to 224x224,
   passed through a frozen ImageNet EfficientNet-B0, cached as 1280-d vectors per frame. Skips clips that are
   already cached.
2. **Model** (`modeling_shots.ipynb`, runs on CPU from the cache).
   - *Part 1, video only:* mean-pool + logistic regression (challenger), LSTM over the 16 frames, a
     shuffled-frame ablation, a label-permutation check, and a match-identification check.
   - *Part 2, video + geometry:* geometry-only logistic regression, multimodal logistic regression (champion)
     and a multimodal MLP.
   - *Reference baselines:* StatsBomb xG and a majority-class predictor.
3. **Evaluate.** Mean +/- std over folds, pooled out-of-fold metrics, calibration, and match-level bootstrap
   95% confidence intervals (2,000 paired resamples).

## Results (pooled out-of-fold, 505 clips, 71 goals)

| Model | ROC-AUC | Average precision |
|---|---|---|
| Video-only, mean-pool + LogReg (challenger) | 0.550 | 0.230 |
| Video-only, LSTM | 0.565 | 0.210 |
| Video + geometry, LogReg (champion) | 0.688 | 0.390 |
| Geometry only (reference) | 0.706 | 0.457 |
| StatsBomb xG (reference) | 0.791 | 0.579 |

- Adding geometry to video beats video-only (AUC +0.138, 95% CI +0.07 to +0.19).
- The champion is statistically tied with geometry-only on AUC and slightly worse on average precision, so
  the video features add no detectable value on top of geometry.
- Temporal modelling (LSTM) shows no benefit over mean pooling; a shuffled-frame control scores as well.
- Fine-tuning the last EfficientNet blocks (Colab, 3 seeds) gave no detectable improvement over frozen features.
  Details are in `Archive/`.

Caveats: 71 goals and 19 matches give wide intervals; the matches are those FIFA chose to publish (mostly
knockouts), so the goal rate is higher than in the full tournaments; results do not claim to generalize beyond
this sample.

## How to run

```bash
pip install torch torchvision scikit-learn opencv-python pandas matplotlib seaborn nbformat nbconvert
python extract_features.py              # skip if features/ is already populated
jupyter nbconvert --to notebook --execute modeling_shots.ipynb
```

The clips and labels must be available locally in the project's shared data folder; they are not stored in
this repository. The fine-tuning notebook in `Archive/` is meant to run on Google Colab with a GPU and reads
the same data from Google Drive.
