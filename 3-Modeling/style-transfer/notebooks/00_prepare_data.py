# Databricks notebook source
# MAGIC %md
# MAGIC # Prepare soccer and anime training data
# MAGIC Uses the assigned AI version 6 runtime. Writes shared manifests and identity/cartoon metrics
# MAGIC before the two training tracks start. Local runs use the same `load_data` function.

# COMMAND ----------
# MAGIC %pip install torch torchvision "scenedetect==0.6.6" "opencv-python-headless==4.11.0.86" "imagehash==4.3.2" "easyocr==1.7.2" "open_clip_torch==2.32.0" "clean-fid==0.1.35" "transformers==4.56.2" "ultralytics==8.3.220" "mlflow>=3.1,<4" "PyYAML==6.0.2" "lpips==0.1.4"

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

from data_prep.ingest import prepare_data
from eval.metrics import baseline_evaluation
from s2a.notebook import finish, parameters
from s2a.runtime import load_config, load_data, set_device

options = parameters(globals(), {
    "environment": "databricks" if "dbutils" in globals() else "local",
    "artifact_root": "", "run_evaluation": "true",
})
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
device = set_device(options["environment"])
config = load_config("preparation")
result = prepare_data(data, config, device)
if options["run_evaluation"].lower() == "true":
    result["evaluation"] = baseline_evaluation(data, config, device)
finish(globals(), result)
