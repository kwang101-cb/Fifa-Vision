# Databricks notebook source
# MAGIC %md
# MAGIC # Test diffusion: source image → base vs. learned LoRA
# MAGIC Training's `validation.png` used text prompts only; it has no source soccer image.
# MAGIC This notebook performs image-to-image inference. It is a diagnostic without ControlNet or
# MAGIC AnimateDiff. Leave `input_path` empty for the frozen test set, or enter your image/directory/video.
# MAGIC Try `strength=0.35` to preserve more input detail; compare `lora_scale=0.25, 0.5, 1.0` explicitly.
# MAGIC `compare_base=true` shows the same inputs/seeds with the adapter disabled as well.
# MAGIC Set `evaluate=false` for a quick custom preview. Video runs the LoRA frame by frame and may flicker.

# COMMAND ----------
HF_TOKEN = "your_token_here"

# COMMAND ----------
# MAGIC %pip install torch torchvision "diffusers==0.35.2" "transformers==4.56.2" "accelerate==1.10.1" "peft==0.17.1" "safetensors==0.6.2" "opencv-python-headless==4.11.0.86" "imageio-ffmpeg==0.6.0" "open_clip_torch==2.32.0" "clean-fid==0.1.35" "ultralytics==8.3.220" "mlflow>=3.1,<4" "PyYAML==6.0.2"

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

from IPython.display import Image, Video, display
import pandas as pd
import yaml
from s2a.notebook import finish, parameters
from s2a.predict import LORA_RUN, run_testing
from s2a.runtime import load_data, set_device

DEFAULTS = {
    "environment": "databricks" if "dbutils" in globals() else "local", "artifact_root": "",
    "input_path": "", "lora_path": "", "evaluate": "true", "frames_per_clip": "4",
    "strength": "0.5", "lora_scale": "1.0", "guidance_scale": "7.5", "inference_steps": "30",
    "compare_base": "true", "prompt": "", "start_s": "0", "duration_s": "3",
    "preview_video": "false", "seed": "3407",
}
options = parameters(globals(), DEFAULTS)
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
training = data.artifacts / "runs/diffusion" / LORA_RUN
print("Original text-only validation prompts:", training / "config.yaml")
if (training / "config.yaml").is_file():
    config = yaml.safe_load((training / "config.yaml").read_text())
    display(pd.DataFrame({"validation_prompt": config["validation_prompts"]}))
print("Actual LoRA training images/captions:", training / "training_manifest.csv")
if (training / "training_manifest.csv").is_file():
    display(pd.read_csv(training / "training_manifest.csv"))

# COMMAND ----------
# Re-read widgets so strength, adapter scale, and input changes apply immediately.
options = parameters(globals(), DEFAULTS)
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
token = HF_TOKEN if HF_TOKEN and HF_TOKEN != "your_token_here" else False
result = run_testing(data, set_device(options["environment"]), "diffusion", options, token)
if "comparison" in result:
    display(Image(filename=result["comparison"]))
if "video" in result:
    display(Video(filename=result["video"]["comparison"], embed=True))
if "metrics" in result:
    display(pd.DataFrame({name: values["overall"] for name, values in result["metrics"].items()}).T)
finish(globals(), result)
