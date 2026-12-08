"""Download the final trained models and pinned public base for offline inference.

Uses the authenticated Databricks CLI; never reads or forwards credentials.
Run with --profile KWANG_FEVM. Large weights are intentionally ignored by Git.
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


def export(output, profile):
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors.torch import save_file
    from track_a_cyclegan.initialization import load_networks
    from track_b_diffusers.base_model import CONFIG_FILES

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

    source = json.loads((lora / "base_model.json").read_text())
    base = output / "diffusion" / "base"
    hf_hub_download(source["repo_id"], source["filename"], revision=source["revision"],
                    local_dir=base, token=False)
    hf_hub_download(source["repo_id"], "README.md", revision=source["revision"],
                    local_dir=base, token=False)
    snapshot_download(source["config_repo_id"], revision=source["config_revision"],
                      allow_patterns=CONFIG_FILES + ["LICENSE*", "README.md"],
                      local_dir=output / "diffusion" / "sd15_config", token=False)

    files = []
    for path in sorted(output.rglob("*")):
        if (not path.is_file() or ".cache" in path.parts or path.name in {"manifest.json", ".gitignore"}
                or path == output / "README.md"):
            continue
        files.append({"path": str(path.relative_to(output)), "bytes": path.stat().st_size,
                      "sha256": sha256(path)})
    result = {"cyclegan": cycle_config,
              "diffusion": {"run_id": LORA_RUN, "step": 3000, "rank": 32,
                            "source": lora_source, "base_model": source},
              "format": "PyTorch state dict safetensors + SD1.5 single-file base + LoRA",
              "files": files, "total_bytes": sum(row["bytes"] for row in files)}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"directory": str(output), "total_bytes": result["total_bytes"],
                      "cyclegan_bytes": sum(r["bytes"] for r in files if r["path"].startswith("cyclegan/")),
                      "diffusion_bytes": sum(r["bytes"] for r in files if r["path"].startswith("diffusion/"))}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", type=Path, default=HERE / "model_artifacts")
    args = parser.parse_args()
    export(args.output.resolve(), args.profile)
