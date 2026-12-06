"""Combine completed continuous evaluations and render source/CycleGAN/base/LoRA videos."""

from pathlib import Path
from contextlib import contextmanager
import json
import shutil
import subprocess
import tempfile

import pandas as pd


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


@contextmanager
def summary_run(data, config):
    import mlflow
    import yaml
    if data.environment == "databricks":
        mlflow.set_tracking_uri("databricks")
        experiment = "/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer/experiments/action_summary"
    else:
        mlflow.set_tracking_uri(f"sqlite:///{data.artifacts / 'mlflow.db'}")
        experiment = "soccer2anime-action-summary"
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="action-shots-part1-comparison") as run:
        output = data.artifacts / "runs/action_summary" / run.info.run_id
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.yaml").write_text(yaml.safe_dump(config))
        mlflow.log_artifact(str(output / "config.yaml"))
        mlflow.set_tags({"project": "soccer2anime", "track": "action_summary"})
        yield mlflow, output


def summarize_actions(data, cycle_result, diffusion_result):
    import imageio_ffmpeg
    cycle = json.loads(Path(cycle_result).read_text())
    diffusion = json.loads(Path(diffusion_result).read_text())
    if cycle["config"]["dataset_fingerprint"] != diffusion["config"]["dataset_fingerprint"]:
        raise ValueError("The two model evaluations used different source windows")
    if cycle["requested_frames"] != diffusion["requested_frames"]:
        raise ValueError("Model evaluations sampled different numbers of frames")
    config = {"seed": 3407, "dataset_fingerprint": cycle["config"]["dataset_fingerprint"],
              "cycle_result": cycle_result, "diffusion_result": diffusion_result}
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    with summary_run(data, config) as (mlflow, output), \
            tempfile.TemporaryDirectory(prefix="s2a-action-summary-") as temporary:
        scratch = Path(temporary)
        entries = {entry["clip_id"]: entry for entry in diffusion["clips"]}
        videos = []
        overall = {**cycle["overall"], **{k: v for k, v in diffusion["overall"].items() if k != "identity"}}
        pd.DataFrame(overall).T.to_csv(output / "overall_metrics.csv")
        records = []
        for number, entry in enumerate(cycle["clips"], 1):
            other = entries[entry["clip_id"]]
            if entry["frames"] != other["frames"]:
                raise ValueError(f"Frame mismatch in {entry['clip_id']}")
            sources = [Path(entry["directory"]) / "comparison.mp4",
                       Path(other["directory"]) / "diffusion_base.mp4",
                       Path(other["directory"]) / "diffusion_lora.mp4"]
            local_sources = [scratch / f"input_{i}.mp4" for i in range(3)]
            for source, local in zip(sources, local_sources):
                shutil.copyfile(source, local)
            local_output = scratch / "comparison.mp4"
            graph = ("[0:v]split=2[a][b];[a]crop=960:540:0:0,setsar=1[src];"
                     "[b]crop=960:540:960:0,setsar=1[cyc];[1:v]setsar=1[base];[2:v]setsar=1[lora];"
                     "[src][cyc]hstack=inputs=2[top];[base][lora]hstack=inputs=2[bottom];"
                     "[top][bottom]vstack=inputs=2[v]")
            command = [ffmpeg, "-y", "-v", "error"]
            for source in local_sources:
                command.extend(["-i", str(source)])
            command.extend(["-filter_complex", graph, "-map", "[v]", "-map", "0:a:0?",
                            "-c:v", "libx264", "-preset", "fast", "-threads", "4", "-crf", "18",
                            "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(local_output)])
            subprocess.run(command, capture_output=True, check=True)
            target = output / "videos" / f"{entry['clip_id']}.mp4"
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(local_output, target)
            videos.append({"clip_id": entry["clip_id"], "comparison": str(target),
                           "score_in_aggregate": entry["score_in_aggregate"],
                           "source_url": entry["source_url"], "source_start_s": entry["source_start_s"],
                           "source_end_s": entry["source_end_s"]})
            for method, values in {**entry["metrics"], **{k: v for k, v in other["metrics"].items() if k != "identity"}}.items():
                records.append({"clip_id": entry["clip_id"], "method": method,
                                "score_in_aggregate": entry["score_in_aggregate"], **values})
            print(json.dumps({"event": "comparison_video", "complete": number, "total": len(cycle["clips"]),
                              "clip": entry["clip_id"]}), flush=True)
        pd.DataFrame(records).to_csv(output / "per_clip_metrics.csv", index=False)
        scored = pd.DataFrame(records)
        scored = scored.loc[scored.score_in_aggregate]
        macro_keys = ["kid", "clip_kid", "pose_pck_0.1", "dino_similarity", "input_warping_error", "output_warping_error"]
        macro = scored.groupby("method")[macro_keys].mean()
        macro.to_csv(output / "macro_clip_metrics.csv")
        pd.DataFrame(videos).to_csv(output / "videos.csv", index=False)
        result = {"status": "complete", "overall": overall,
                  "macro_by_clip": {name: {key: (None if pd.isna(value) else float(value)) for key, value in values.items()}
                                    for name, values in macro.to_dict("index").items()}, "videos": videos,
                  "cycle_result": cycle_result, "diffusion_result": diffusion_result,
                  "requested_frames": cycle["requested_frames"], "requested_clips": cycle["requested_clips"],
                  "aggregate_clips": cycle["aggregate_clips"], "layout": "top: source | CycleGAN; bottom: diffusion base | LoRA",
                  "temporal_fps": cycle["config"]["temporal_fps"],
                  "diagnostic_scope": "Owner-selected source windows; not a replacement for the frozen held-out benchmark"}
        atomic_json(output / "result.json", result)
        mlflow.log_artifact(str(output / "result.json"))
        mlflow.log_artifact(str(output / "overall_metrics.csv"))
        mlflow.log_artifact(str(output / "per_clip_metrics.csv"))
        mlflow.log_artifact(str(output / "macro_clip_metrics.csv"))
        for method, values in overall.items():
            mlflow.log_metrics({f"{method}_{key}": value for key, value in values.items() if isinstance(value, (int, float))})
        result["result_path"] = str(output / "result.json")
        return result
