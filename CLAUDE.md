# Shot Goal Prediction — Advanced Computer Vision Final Project

## Goal
Problem 1: binary VIDEO classification. Given a short broadcast clip of a soccer
shot, predict the probability it results in a goal (`is_goal`). This is framed as
classification: the model outputs a goal probability, evaluated with ROC/AUC, F1,
and a confusion matrix, and benchmarked against StatsBomb `xg`.

## Course rule (do not break)
This is a computer-vision course: the model's input MUST be the VIDEO (pixels).
The structured columns in labels.csv are LABELS / METADATA for EDA and evaluation
only — never model inputs.

## Folder layout
- `1. Data/` — all data (read-only source)
  - `1. Data/preliminary_training/` — THE dataset for this problem (use this)
  - `1. Data/shot_data/`, `1. Data/all_event_clips/` — IGNORE for Problem 1
- `2. EDA/` — write EDA notebooks and figures here
- `3. Modeling/`, `4. Model Ops/`, `5. Final Outputs/` — later stages

## Data: `1. Data/preliminary_training/`
- `labels.csv` — one row per clip (505 rows), key = `clip_id`. Includes:
  - `is_goal` (bool) = TARGET
  - `clip_file` — path to the .mp4 (relative to preliminary_training/)
  - `competition`, `season` — World Cup 2018 and 2022
  - shot info: `shot_type`, `body_part`, `technique`, `play_pattern`,
    `under_pressure`, `first_time`, `x`, `y`, `minute`, `team`, `player`
  - timing: `shot_t_in_clip_s` (= 10.0), `clip_duration_s` (= 13.0),
    `possession_start_t_in_clip_s` (negative if the move started before the clip)
  - QA / coverage: `has_360`, `n_players_freeze_frame`, `qa_wide_view_at_shot`,
    `status` (all rows are "ok")
  - `xg` — StatsBomb expected goals. COMPARISON BASELINE ONLY, never an input.
- `clips/{clip_id}.mp4` — 720p (1280x720), 30 fps, no audio, 13 s
  (10 s before the shot → 3 s after). The shot is at 10.0 s.
- `freeze_frames/{clip_id}.json` — player positions at the shot moment, on
  StatsBomb's 120x80 pitch, attacking left→right.

## Hard rules — data leakage
- NEVER use these as model inputs (they encode what happened after the shot):
  `outcome`, `on_target`, `end_x`, `end_y`, `end_z`, `xg`, `pass_recipient`,
  and anything describing the result.
- VIDEO leakage: the broadcast often cuts to the goal celebration within ~1 s of
  a goal, so the frame AT the shot can reveal the outcome. Use frames only up to
  `shot_t_in_clip_s - 1.5` (i.e. <= 8.5 s into the clip), or earlier. 2 s before
  is safer.
- Exclude `is_shootout == True` (penalty shootout kicks) from training/analysis.

## Things to keep in mind
- Class imbalance: goals are ~14% of clips (71 of 505). Prefer F1 / ROC-AUC over
  raw accuracy; a model that predicts "no goal" every time still hits ~86%.
- `has_360` is False for all 2018 clips and a few 2022 clips.
- Selection bias: the 19 matches are the games FIFA chose to upload (mostly
  knockouts), so the goal rate is higher than the full tournaments. Don't
  over-claim generalization.
- Split by match (not randomly by clip) when evaluating, so shots from the same
  match don't land in both train and test.

## Environment
Python. Use pandas and matplotlib for structured/plotting work, and
opencv-python (`cv2`) for reading video frames. Install packages as needed.
