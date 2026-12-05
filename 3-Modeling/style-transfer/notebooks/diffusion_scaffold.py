# Databricks notebook source
# MAGIC %md
# MAGIC # Diffusion training
# MAGIC This existing workspace entry now runs the style LoRA training notebook.
# MAGIC Set HF_TOKEN in the primary notebook when accessing a gated Hugging Face repository.

# COMMAND ----------
# MAGIC %run ./notebooks/02_train_diffusion

# COMMAND ----------
if "dbutils" not in globals():
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("02_train_diffusion.py")), run_name="__main__")
