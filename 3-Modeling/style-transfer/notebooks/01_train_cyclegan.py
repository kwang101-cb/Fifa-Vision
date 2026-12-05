# Databricks notebook source
# MAGIC %md
# MAGIC # Track A — CycleGAN training
# MAGIC Uses one dedicated H100 on AI environment version 6. `benchmark` runs 500 optimizer steps
# MAGIC and saves a resumable checkpoint. `train` continues the configured epoch schedule.

# COMMAND ----------
# MAGIC %pip install torch torchvision "mlflow>=3.1,<4" "PyYAML==6.0.2"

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

from s2a.notebook import finish, parameters
from s2a.runtime import load_config, load_data, set_device
from track_a_cyclegan.train import train_cyclegan

options = parameters(globals(), {
    "environment": "databricks" if "dbutils" in globals() else "local",
    "artifact_root": "", "run_mode": "benchmark", "resume_checkpoint": "", "allow_long_run": "false",
})
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
device = set_device(options["environment"])
config = load_config("cyclegan")
config["allow_long_run"] = options["allow_long_run"].lower() == "true"
result = train_cyclegan(data, config, device, mode=options["run_mode"], resume=options["resume_checkpoint"])
finish(globals(), result)
