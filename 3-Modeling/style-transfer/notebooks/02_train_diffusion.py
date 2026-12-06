# Databricks notebook source
# MAGIC %md
# MAGIC # Track B — SD1.5 style LoRA training
# MAGIC Uses a second dedicated H100 on AI environment version 6. Pilot benchmarks use caption
# MAGIC candidates. Full training reads the owner-reviewed `lora_curated.csv` manifest.
# MAGIC Set `allow_unreviewed_data=true` to train on candidates, logged as unreviewed.
# MAGIC Shot distributions are logged without enforcing a close-up cap or quota.
# MAGIC An optional training shot filter does not change the held-out evaluation set.

# COMMAND ----------
# Databricks reads the token at runtime; local runs may fill the placeholder.
if "dbutils" in globals():
    HF_TOKEN = dbutils.secrets.get(scope="kwang_hf", key="token")
else:
    HF_TOKEN = "your_token_here"

# COMMAND ----------
# MAGIC %pip install torch torchvision "diffusers==0.35.2" "transformers==4.56.2" "accelerate==1.10.1" "peft==0.17.1" "safetensors==0.6.2" "mlflow>=3.1,<4" "PyYAML==6.0.2"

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
from track_b_diffusers.lora.train import train_lora

options = parameters(globals(), {
    "environment": "databricks" if "dbutils" in globals() else "local",
    "artifact_root": "", "run_mode": "benchmark", "resume_checkpoint": "", "allow_long_run": "false",
    "training_shot_types": "",
    "max_run_seconds": "", "allow_unreviewed_data": "false",
})
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
device = set_device(options["environment"])
config = load_config("diffusion")
config["allow_long_run"] = options["allow_long_run"].lower() == "true"
config["style_lora"]["allow_unreviewed_data"] = options["allow_unreviewed_data"].lower() == "true"
if options["max_run_seconds"]:
    config["max_run_seconds"] = int(options["max_run_seconds"])
    if config["max_run_seconds"] <= 0:
        raise ValueError("max_run_seconds must be positive")
if options["training_shot_types"]:
    config["style_lora"]["training_shot_types"] = [value.strip().lower()
        for value in options["training_shot_types"].split(",") if value.strip()]
token = HF_TOKEN if HF_TOKEN and HF_TOKEN != "your_token_here" else False
result = train_lora(data, config, device, mode=options["run_mode"],
                    resume=options["resume_checkpoint"], hf_token=token)
finish(globals(), result)
