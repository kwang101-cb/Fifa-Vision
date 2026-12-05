# Databricks notebook source
# MAGIC %md
# MAGIC # CycleGAN training
# MAGIC This existing workspace entry now runs the training notebook.

# COMMAND ----------
# MAGIC %run ./notebooks/01_train_cyclegan

# COMMAND ----------
if "dbutils" not in globals():
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("01_train_cyclegan.py")), run_name="__main__")
