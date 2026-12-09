# FIFA Vision

Advanced Computer Vision final project, ADSP 32023. **Team 8:** Hannah Ko,
Kelly Sun, Kevin Wang and Hai Hong Yang.

We investigate two questions using World Cup broadcast footage:

1. **Goal prediction:** can video before a shot predict whether it becomes a goal?
2. **Soccer-to-anime transfer:** can a model change the appearance of soccer footage
   while preserving the players, ball and pitch?

## Read and run

| Location | Contents |
|---|---|
| [2-EDA](2-EDA/) | Dataset exploration notebook, figures and summary tables |
| [Shot classification](3-Modeling/shot-classification/README.md) | Video models, comparison baselines, training notebooks and final results |
| [Style transfer](3-Modeling/style-transfer/README.md) | Data preparation, CycleGAN and LoRA training, evaluation and final weights |
| [Demo app](4-Model-Ops/demo_app/README.md) | One local web app for both problems |
| [Goal prediction service](4-Model-Ops/shot_goal_service/README.md) | Saved classifier and standalone inference service |
| [5-Final Outputs](5-Final%20Outputs/) | Project paper and presentation |

## Run the demo

Use Python 3.11. From the repository root:

```bash
cd 4-Model-Ops/demo_app
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
python app.py
```

Open **http://127.0.0.1:7860**. On Windows, activate with
`.venv\Scripts\activate` instead. If the environment is already installed,
activate it and run `python app.py`.

- The **goal prediction** tab displays saved predictions from unseen matches;
  uploaded clips use the saved video-only classifier.
- The **soccer-to-anime** tab runs the final CycleGAN generator or diffusion LoRA
  on an image or short video. CycleGAN's weights are included. Diffusion also
  needs its separately downloaded anime base; see the style-transfer README.
- Video examples require the separately supplied media. The app still shows
  results and accepts your own inputs without those files.

## Main findings

The video-only goal models achieve ROC-AUC of **0.550–0.565**, compared with
**0.791** for StatsBomb xG on the same match-grouped evaluation. Shot geometry is
an explicitly separate reference experiment; it is not an input to the deployed
video model.

For style transfer, CycleGAN preserves more scene structure but produces weak
anime conversion. Diffusion with LoRA looks more like the anime references but
changes players, kits and pitch geometry. Neither model achieves reliable,
action-preserving transfer. Current videos apply image models independently to
each frame and can flicker.

## Data and evaluation rules

The source shot dataset contains **505 clips from 19 World Cup 2018/2022 matches**,
including **71 goals**. Each clip lasts about 13 seconds, with the shot at second
10. Source labels and clips are supplied separately under
`Raw_Data/preliminary_training/`, or through `SHOTS_DATA_DIR`.

Goal-prediction models use **video pixels only**, sampled from 4.0–8.5 seconds.
Labels and structured metadata support EDA and evaluation. Outcome fields,
post-shot footage and xG are excluded from video-model inputs. Shootout kicks are
excluded, and train/test splits are grouped by match. The selected highlight
clips used for style-transfer diagnostics are not goal-prediction examples.
The published-match selection and small number of goals limit generalization.

## What is included

The repository includes source code, notebooks, saved evaluation tables, figures,
the deployed goal classifier, and **two final style-transfer weight files**:

- CycleGAN real-to-anime generator: **45.52 MB**.
- Final rank-32 LoRA adapter: **25.55 MB**.

Raw videos, generated comparison videos, optimizer/resume checkpoints, local
Python environments, upload ledgers and operational notes are excluded. The
**5.673 GB diffusion base is downloaded separately**. Its pinned configuration
and tokenizer files are included. Source licenses and model attribution are
retained alongside the relevant code/configuration.

## Make the submission ZIP

From the repository root, after committing the final changes:

```bash
git archive --format=zip --prefix=Fifa-Vision/ --output=Fifa-Vision-submission.zip HEAD
```

This packages the committed assignment files, including the two trained weights.
It excludes `.git`, raw data, caches, local environments and the full diffusion
base. Zipping the entire working folder directly can include those large local
files despite `.gitignore`.
