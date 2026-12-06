# Databricks notebook source
# MAGIC %md
# MAGIC # Evaluate identity and cartoon baselines
# MAGIC Separate from data preparation so preparation progress and elapsed time stay visible.

# COMMAND ----------
# MAGIC %pip install torch torchvision "opencv-python-headless==4.11.0.86" "open_clip_torch==2.32.0" "clean-fid==0.1.35" "transformers==4.56.2" "ultralytics==8.3.220" "mlflow>=3.1,<4" "PyYAML==6.0.2"

# COMMAND ----------
from pathlib import Path
import sys

roots = [Path.cwd(), Path.cwd() / "3-Modeling/style-transfer",
         Path("/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer")]
if "__file__" in globals():
    roots.insert(0, Path(__file__).resolve().parents[1])
project = next(root for candidate in roots for root in (candidate, *candidate.parents)
               if (root / "s2a/runtime.py").exists())
sys.path.insert(0, str(project))

from eval.metrics import baseline_evaluation
from s2a.notebook import finish, parameters
from s2a.runtime import load_config, load_data, set_device

options = parameters(globals(), {
    "environment": "databricks" if "dbutils" in globals() else "local", "artifact_root": "",
})
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
result = baseline_evaluation(data, load_config("preparation"), set_device(options["environment"]))
finish(globals(), result)
