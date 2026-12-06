"""Makes the Problem 1 package (shots/) importable from this folder.

Works in both copies of the project:
  - GitHub:       3-Modeling/shot-classification  (next to 4-Model-Ops/)
  - Google Drive: 3. Modeling                     (next to 4. Model Ops/)
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_CANDIDATES = [
    HERE.parents[1] / "3-Modeling" / "shot-classification",   # GitHub layout
    HERE.parents[1] / "3. Modeling",                          # Google Drive layout
]
# Override with SHOTS_PROJECT_DIR (used by the Docker image, or if the folders are laid out differently).
_env = os.environ.get("SHOTS_PROJECT_DIR")
MODELING = Path(_env) if _env else next((p for p in _CANDIDATES if (p / "shots").is_dir()), _CANDIDATES[0])
if str(MODELING) not in sys.path:
    sys.path.insert(0, str(MODELING))
MODEL_DIR = HERE / "model"
MODEL_PATH = MODEL_DIR / "shot_goal_model.joblib"
