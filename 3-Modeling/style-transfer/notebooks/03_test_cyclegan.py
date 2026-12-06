# Databricks notebook source
# MAGIC %md
# MAGIC # Test CycleGAN: source frames, your images, or video
# MAGIC Leave `input_path` empty to evaluate the frozen soccer test frames. Otherwise enter an image,
# MAGIC image directory, or MP4/MOV/MKV path in a Volume (local paths work with `environment=local`).
# MAGIC Set `evaluate=false` for a quick custom-media preview. Video is an independent-frame baseline;
# MAGIC the temporal CycleGAN model has not been trained. `start_s` and `duration_s` select a video segment.

# COMMAND ----------
# MAGIC %pip install torch torchvision "opencv-python-headless==4.11.0.86" "imageio-ffmpeg==0.6.0" "open_clip_torch==2.32.0" "clean-fid==0.1.35" "transformers==4.56.2" "ultralytics==8.3.220" "mlflow>=3.1,<4" "PyYAML==6.0.2"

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
from s2a.notebook import finish, parameters
from s2a.predict import CYCLE_RUN, run_testing
from s2a.runtime import load_data, set_device

DEFAULTS = {
    "environment": "databricks" if "dbutils" in globals() else "local", "artifact_root": "",
    "input_path": "", "checkpoint": "", "evaluate": "true", "frames_per_clip": "4",
    "start_s": "0", "duration_s": "3", "preview_video": "false", "seed": "3407",
}
options = parameters(globals(), DEFAULTS)
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
source_manifest = data.artifacts / "runs/cyclegan" / CYCLE_RUN / "samples.csv"
print("Original training-preview provenance:", source_manifest)
if source_manifest.is_file():
    display(pd.read_csv(source_manifest)[["input_path", "source_path", "timestamp_s", "image_path"]])

# COMMAND ----------
# Re-read widgets so changing a path only requires re-running this final cell.
options = parameters(globals(), DEFAULTS)
data = load_data(options["environment"], artifact_root=options["artifact_root"] or None)
result = run_testing(data, set_device(options["environment"]), "cyclegan", options)
if "comparison" in result:
    display(Image(filename=result["comparison"]))
if "video" in result:
    display(Video(filename=result["video"]["comparison"], embed=True))
if "metrics" in result:
    display(pd.DataFrame({name: values["overall"] for name, values in result["metrics"].items()}).T)
finish(globals(), result)
