# Databricks notebook source
# MAGIC %md
# MAGIC # Part 1 — all-model comparison videos and scores
# MAGIC Video layout: top row source | CycleGAN, bottom row diffusion base | diffusion LoRA.

# COMMAND ----------
# MAGIC %pip install "imageio-ffmpeg==0.6.0" "mlflow-skinny>=3.1,<4" "PyYAML==6.0.2" pandas

# COMMAND ----------
from pathlib import Path
import sys
roots = [Path.cwd(), Path.cwd() / "3-Modeling/style-transfer", Path("/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer")]
if "__file__" in globals():
    roots.insert(0, Path(__file__).resolve().parents[1])
project = next(root for candidate in roots for root in (candidate, *candidate.parents) if (root / "s2a/runtime.py").exists())
sys.path.insert(0, str(project))

from types import SimpleNamespace
from IPython.display import Video, display
import pandas as pd
from s2a.notebook import parameters, finish
from eval.action_summary import summarize_actions
options = parameters(globals(), {"environment": "databricks" if "dbutils" in globals() else "local",
    "artifact_root": "", "cycle_result": "", "diffusion_result": ""})
artifacts = Path(options["artifact_root"] or ("/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts" if options["environment"] == "databricks" else project / "artifacts"))
data = SimpleNamespace(environment=options["environment"], artifacts=artifacts)
result = summarize_actions(data, options["cycle_result"], options["diffusion_result"])
display(pd.DataFrame(result["overall"]).T)
display(pd.DataFrame(result["videos"]))
shortest = min(result["videos"], key=lambda row: row["source_end_s"] - row["source_start_s"])
display(Video(filename=shortest["comparison"], embed=True))
finish(globals(), {"status": result["status"], "result_path": result["result_path"], "overall": result["overall"], "video_count": len(result["videos"])})
