# Databricks notebook source
# MAGIC %md
# MAGIC # Part 1 action shots — diffusion
# MAGIC Evaluates every requested clip at 12 continuous frames/sec using the completed checkpoints.
# MAGIC Scene cuts are excluded from temporal pairs. Existing per-clip commits are reused on repair.
# MAGIC This is frame-independent model inference; no temporal model is introduced.

# COMMAND ----------
HF_TOKEN = "your_token_here"

# COMMAND ----------
# MAGIC %pip install torch torchvision "opencv-python-headless==4.11.0.86" "imageio-ffmpeg==0.6.0" "scenedetect==0.6.6" "open_clip_torch==2.32.0" "clean-fid==0.1.35" "transformers==4.56.2" "ultralytics==8.3.220" "mlflow>=3.1,<4" "PyYAML==6.0.2" "diffusers==0.35.2" "accelerate==1.10.1" "peft==0.17.1" "safetensors==0.6.2"

# COMMAND ----------
from pathlib import Path
import sys
roots = [Path.cwd(), Path.cwd() / "3-Modeling/style-transfer", Path("/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer")]
if "__file__" in globals():
    roots.insert(0, Path(__file__).resolve().parents[1])
project = next(root for candidate in roots for root in (candidate, *candidate.parents) if (root / "s2a/runtime.py").exists())
sys.path.insert(0, str(project))

from s2a.notebook import parameters, finish
from s2a.runtime import load_data, set_device
from eval.action_shots import run_action_evaluation
options = parameters(globals(), {"environment": "databricks" if "dbutils" in globals() else "local",
    "artifact_root": "", "input_manifest": "", "temporal_fps": "12", "batch_size": "4",
    "strength": "0.5", "lora_scale": "1.0", "inference_steps": "30", "seed": "3407"})
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
token = globals().get("HF_TOKEN", False)
token = token if token and token != "your_token_here" else False
result = run_action_evaluation(data, set_device(options["environment"]), "diffusion", options, token)
if "dbutils" in globals():
    dbutils.jobs.taskValues.set(key="result_path", value=result["result_path"])
finish(globals(), {key: result[key] for key in ["status", "result_path", "overall", "requested_clips", "requested_frames", "aggregate_clips"]})
