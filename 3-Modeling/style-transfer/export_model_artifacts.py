"""Download the final trained models and pinned public base for offline inference.

Uses the authenticated Databricks CLI; never reads or forwards credentials.
Use --base-only with the submitted weights, or --profile KWANG_FEVM to recreate
the exports from the original training runs. Only final trained weights enter Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
VOLUME = "/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts"
CYCLE_RUN = "87ec5dfc439c48cabe721c089dd490f4"
LORA_RUN = "135e8752bbdb4487bdd51c6b1d232054"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def volume_file(source, target, expected_size, profile):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == expected_size:
        return
    pending = target.with_suffix(target.suffix + ".partial")
    subprocess.run(["databricks", "fs", "cp", "dbfs:" + source, str(pending),
                    "--overwrite", "--profile", profile], check=True)
    if pending.stat().st_size != expected_size:
        raise ValueError(f"Incomplete download: {source}")
    pending.replace(target)


def download_base(output):
    """Fetch only the pinned public base/configs; no Databricks access is needed."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from track_b_diffusers.base_model import CONFIG_FILES
    source = json.loads((output / "diffusion/lora/base_model.json").read_text())
    base = output / "diffusion/base"
    hf_hub_download(source["repo_id"], source["filename"], revision=source["revision"],
                    local_dir=base, token=False)
    hf_hub_download(source["repo_id"], "README.md", revision=source["revision"],
                    local_dir=base, token=False)
    snapshot_download(source["config_repo_id"], revision=source["config_revision"],
                      allow_patterns=CONFIG_FILES + ["LICENSE*", "README.md"],
                      local_dir=output / "diffusion/sd15_config", token=False)
    return source


def write_manifest(output):
    """Inventory the submission files, excluding local base/resume/test artifacts."""
    cycle = json.loads((output / "cyclegan/config.json").read_text())
    source = json.loads((output / "diffusion/lora/base_model.json").read_text())
    weights = {"cyclegan/generator.safetensors", "diffusion/lora/pytorch_lora_weights.safetensors"}
    paths = [output / name for name in sorted(weights | {
        "cyclegan/config.json", "diffusion/lora/base_model.json", "requirements.txt"})]
    paths.extend(path for path in (output / "diffusion/sd15_config").rglob("*")
                 if path.is_file() and ".cache" not in path.parts)
    card = output / "diffusion/base/README.md"
    if card.is_file():
        paths.append(card)
    files = [{"path": str(path.relative_to(output)), "bytes": path.stat().st_size,
              "sha256": sha256(path)} for path in sorted(paths)]
    result = {"cyclegan": cycle,
              "diffusion": {"run_id": LORA_RUN, "step": 3000, "rank": 32, "base_model": source},
              "format": "Final CycleGAN generator and LoRA adapter, in safetensors format",
              "files": files, "total_bytes": sum(row["bytes"] for row in files),
              "trained_weight_bytes": sum(row["bytes"] for row in files if row["path"] in weights),
              "external_dependencies": [{"path": "diffusion/base/" + source["filename"],
                                         "repo_id": source["repo_id"], "revision": source["revision"],
                                         "included_in_submission": False}]}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def export(output, profile):
    import torch
    from safetensors.torch import save_file
    from track_a_cyclegan.initialization import load_networks

    cycle = output / "cyclegan"
    lora = output / "diffusion" / "lora"
    cycle_source = f"{VOLUME}/runs/cyclegan/{CYCLE_RUN}/checkpoints/latest.pt"
    lora_source = f"{VOLUME}/runs/diffusion/{LORA_RUN}/checkpoints/step_003000"
    volume_file(cycle_source, cycle / "training_checkpoint.pt", 495135383, profile)
    volume_file(lora_source + "/base_model.json", lora / "base_model.json", 347, profile)
    volume_file(lora_source + "/pytorch_lora_weights.safetensors",
                lora / "pytorch_lora_weights.safetensors", 25548064, profile)

    # This is our own trusted training checkpoint. Only this export reads its
    # optimizer/RNG pickle; the demo uses the extracted tensor-only safetensors.
    state = torch.load(cycle / "training_checkpoint.pt", map_location="cpu", weights_only=False)
    networks, vendor = load_networks()
    if state["vendor_revision"] != vendor["revision"]:
        raise ValueError("Training checkpoint differs from bundled architecture")
    model = networks.define_G(3, 3, 64, "resnet_9blocks", norm="instance", use_dropout=False)
    model.load_state_dict(state["g_ab"], strict=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in state["g_ab"].items()},
              str(cycle / "generator.safetensors"),
              metadata={"direction": "real_to_anime", "run_id": CYCLE_RUN, "step": str(state["step"])})
    cycle_config = {"run_id": CYCLE_RUN, "step": state["step"], "vendor_revision": vendor["revision"],
                    "architecture": "resnet_9blocks", "input_nc": 3, "output_nc": 3,
                    "ngf": 64, "norm": "instance", "use_dropout": False, "source": cycle_source}
    (cycle / "config.json").write_text(json.dumps(cycle_config, indent=2) + "\n")
    del state, model

    download_base(output)
    result = write_manifest(output)
    print(json.dumps({"directory": str(output), "total_bytes": result["total_bytes"],
                      "trained_weight_bytes": result["trained_weight_bytes"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="Databricks profile, required only to re-export training checkpoints")
    parser.add_argument("--base-only", action="store_true", help="Download the public base for the included LoRA")
    parser.add_argument("--output", type=Path, default=HERE / "model_artifacts")
    args = parser.parse_args()
    if args.base_only:
        output = args.output.resolve()
        download_base(output)
        result = write_manifest(output)
        print(json.dumps({"directory": str(output), "trained_weight_bytes": result["trained_weight_bytes"]}, indent=2))
    elif args.profile:
        export(args.output.resolve(), args.profile)
    else:
        parser.error("Use --base-only, or supply --profile to re-export from Databricks")
