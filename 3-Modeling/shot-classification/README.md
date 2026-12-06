# Shot goal prediction from video (Problem 1)

Binary video classification: given a 13 s broadcast clip of a World Cup shot (2018 and 2022), predict the
probability that the shot is a goal (`is_goal`). Models are evaluated with ROC-AUC, average precision, F1 and
Brier score, and benchmarked against StatsBomb expected goals (xG).

**Headline result:** video-only models are close to chance (pooled ROC-AUC about 0.55 to 0.57). Adding shot
geometry (distance, angle, shot type) raises AUC to 0.69, but geometry alone does as well, so the video adds
nothing measurable on top of it. Fine-tuning the CNN did not change this.

## Start here: the notebooks

Run them in order. Each one says what it reads and writes.

| Notebook | What it does | Needed? |
|---|---|---|
| `notebooks/00_extract_features.py` | Samples 16 frames per clip (4.0 to 8.5 s), runs a frozen EfficientNet-B0, caches one `(16, 1280)` array per clip in `features/`. Skips clips already cached. | Only to rebuild `features/` (already done for all 505 clips) |
| `notebooks/01_video_models.ipynb` | **The vision models.** Champion (LSTM over frames) vs challenger (mean-pool + logistic regression), shuffled-frame ablation, baselines, metrics, bootstrap CIs, sanity checks, findings. | **Yes** |
| `notebooks/02_hybrid_geometry.ipynb` | **Hybrid models** (video + StatsBomb shot geometry) and the geometry-only reference. Answers: what does geometry add, and what does video add on top? | **Yes** |
| `notebooks/03_results_summary.ipynb` | Reads the saved results and shows the headline table and the figures for the paper. Trains nothing. | **Yes** (for the writeup) |
| `archive_finetune/finetune_shots_colab.ipynb` | Fine-tuning experiment (Colab, GPU). No improvement; kept for the record. | No |

## Model naming

| Term | Meaning |
|---|---|
| **Champion / challenger** | The two **video-only (pixels)** models: LSTM over the 16 frames vs mean-pool + logistic regression |
| **Hybrid** | Video features **plus StatsBomb shot geometry**. The geometry is event data, not pixels, so the hybrid is not a pure vision model |
| **Reference** | Baselines that are not vision models: geometry-only, distance + angle only, StatsBomb xG, majority class |

## Folder contents

```
3-Modeling/shot-classification/
|-- README.md
|-- requirements.txt
|-- configs/shots.yaml        all settings: frame window, folds, seeds, grids, bootstrap size
|-- notebooks/                00_extract_features.py, 01_video_models, 02_hybrid_geometry, 03_results_summary
|-- shots/                    importable code used by the notebooks
|   |-- config.py             paths and config loading
|   |-- data.py               labels, cached features, match-grouped folds, geometry columns, leakage asserts
|   |-- models.py             challenger, LSTM, geometry, hybrid heads
|   |-- metrics.py            AUC/AP/F1/Brier, prior correction, prevalence threshold, match bootstrap
|   |-- plots.py              all figures
|   `-- names.py              model names, roles, colours
|-- tests/test_contracts.py   leakage-window, input-column and split checks (python tests/test_contracts.py)
|-- features/efficientnet_b0/ cached features, one (16, 1280) .npy per clip (+ _meta.json)
|-- results/                  CSV tables and out-of-fold predictions written by notebooks 01 and 02
|-- figures/                  PNG figures written by notebooks 01 and 02
`-- archive_finetune/         finished side experiment (see its README); nothing else depends on it
```

## Data and rules

| Item | Source |
|---|---|
| Video clips (505 clips, 1280x720, 30 fps, 13 s, shot at 10.0 s) | FIFA broadcast footage; not redistributed in this repo |
| Labels (`is_goal`), shot metadata, xG, freeze frames | StatsBomb open data |
| Clip timing alignment | Project team (synced to the broadcast clock, about +/-1 s) |

- **Model input is video pixels.** Structured columns are labels or metadata. The one exception is the clearly
  labelled hybrid experiment (notebook 02).
- **No leakage.** Frames come only from 4.0 s to 8.5 s of the clip (shot time minus 1.5 s), because the broadcast
  often cuts to a celebration right after a goal. `outcome`, `on_target`, `end_x/y/z`, `xg` and `pass_recipient`
  are never model inputs (asserted in code).
- **Split by match.** 5-fold `GroupKFold` grouped by `match_id` (19 matches), so no match appears in both train
  and test. Penalty shootout kicks are excluded.
- **Class imbalance.** 71 of 505 clips (14.1%) are goals. Use ROC-AUC, average precision and F1, not accuracy.

## Results (pooled out-of-fold, 505 clips, 71 goals)

| Model | Role | ROC-AUC | Average precision |
|---|---|---|---|
| Video LSTM | vision, champion | 0.565 | 0.210 |
| Video mean-pool + LogReg | vision, challenger | 0.550 | 0.230 |
| Hybrid LogReg (video + geometry) | hybrid | 0.688 | 0.390 |
| Geometry-only LogReg | reference | 0.706 | 0.457 |
| StatsBomb xG | reference | 0.791 | 0.579 |

- Neither video-only model clearly wins, and shuffling frame order does not hurt the LSTM, so there is no sign
  it uses temporal order.
- Adding geometry to video beats video-only (AUC +0.138, 95% CI +0.07 to +0.19).
- The hybrid is statistically tied with geometry-only on AUC and slightly worse on average precision, so the
  video adds no detectable value on top of geometry.
- Fine-tuning the last EfficientNet blocks (Colab, 3 seeds) gave no detectable improvement over frozen features.

Caveats: 71 goals and 19 matches give wide intervals; the matches are those FIFA chose to publish (mostly
knockouts), so the goal rate is higher than in the full tournaments; results do not claim to generalize beyond
this sample.

## How to run

```bash
pip install -r requirements.txt
python notebooks/00_extract_features.py        # skip if features/ is already populated
jupyter nbconvert --to notebook --execute --inplace notebooks/01_video_models.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_hybrid_geometry.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_results_summary.ipynb
```

The clips and labels must be available locally; they are not stored in this repository. The code looks for
`preliminary_training/` in the locations listed in `configs/shots.yaml` (or set the `SHOTS_DATA_DIR`
environment variable). Notebooks 01 and 02 take a few minutes each on CPU.
