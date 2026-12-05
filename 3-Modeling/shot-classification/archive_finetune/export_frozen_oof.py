"""Export the out-of-fold predictions of the EXISTING frozen-feature models (read-only helper).

Why: the Colab fine-tuning notebook compares its model against the frozen-feature models in one table
with bootstrap CIs, which needs their per-clip out-of-fold predictions. The existing notebook only
keeps summary metrics, so this script re-executes that notebook's code cells IN MEMORY (same code,
same seeds) and writes the predictions to a NEW file:  3. Modeling/Archive/oof_frozen.csv

Nothing in modeling_shots.ipynb, features/, or figures/ is modified: figure and CSV writes inside the
executed cells are disabled, and the notebook file itself is only read.

Usage (from anywhere):  python "3. Modeling/Archive/export_frozen_oof.py"      (takes ~8 min on CPU)
"""
import os, io, contextlib, warnings
import numpy as np, pandas as pd, nbformat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))              # 3. Modeling/Archive
MODEL = os.path.dirname(HERE)                                   # 3. Modeling (holds modeling_shots.ipynb and features/)
NB = os.path.join(MODEL, "modeling_shots.ipynb")
OUT = os.path.join(HERE, "oof_frozen.csv")

_orig_to_csv = pd.DataFrame.to_csv            # keep the real writer for our single output file
_orig_savefig = plt.savefig
pd.DataFrame.to_csv = lambda *a, **k: None    # executed cells must not write anything
pd.Series.to_csv = lambda *a, **k: None
plt.savefig = lambda *a, **k: None
warnings.filterwarnings("ignore")

os.chdir(MODEL)                               # the notebook uses paths relative to its own folder
nb = nbformat.read(NB, 4)
ns = {"__name__": "__main__"}
n = 0
for c in nb.cells:
    if c.cell_type != "code": continue
    n += 1
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(c.source, f"<cell {n}>", "exec"), ns)
    print(f"executed code cell {n}", flush=True)

d, y, groups, folds, oof, P2 = ns["d"], ns["y"], ns["groups"], ns["folds"], ns["oof"], ns["P2"]
fold_id = np.zeros(len(d), int)
for k, (_, te) in enumerate(folds): fold_id[te] = k
df = pd.DataFrame({"clip_id": d.clip_id.values, "match_id": groups, "is_goal": y, "fold": fold_id})
for name, p in P2.items(): df[name] = p
df["Ablation: LSTM, shuffled frames"] = oof["Ablation: LSTM, shuffled frames"]
_orig_to_csv(df, OUT, index=False)
print("wrote", OUT, df.shape)
print("columns:", list(df.columns))
