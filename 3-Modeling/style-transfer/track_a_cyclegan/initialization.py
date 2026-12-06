"""Load bundled network definitions and optional compatible Hugging Face weights."""

import hashlib
import importlib.util
import json
from pathlib import Path


def load_networks(source_root=None):
    root = Path(source_root) if source_root is not None else Path(__file__).parent / "vendor"
    source = json.loads((root / "source.json").read_text())
    for filename in ("networks.py", "LICENSE.md"):
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != source["sha256"][filename]:
            raise ValueError(f"Bundled CycleGAN {filename} differs from its pinned source manifest")
    spec = importlib.util.spec_from_file_location("s2a_bundled_cyclegan_networks", root / "networks.py")
    networks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(networks)
    return networks, source


def build_models(device, width=64):
    networks, source = load_networks()
    generators = [networks.define_G(3, 3, width, "resnet_9blocks", norm="instance", use_dropout=False,
                                    init_type="normal", init_gain=.02) for _ in range(2)]
    discriminators = [networks.define_D(3, width, "basic", norm="instance", init_type="normal",
                                        init_gain=.02) for _ in range(2)]
    # Pinned constructors return uninitialized CPU modules. Avoid upstream init_net's
    # automatic CUDA selection: placement and normal(0, .02) initialization are explicit.
    for model in generators + discriminators:
        networks.init_weights(model, init_type="normal", init_gain=.02)
        model.to(device)
    return generators, discriminators, source


def initialize_from_hub(generators, sources, hf_token=False):
    """Load flat safetensor state dicts into our own architecture, with strict matching.

    The Hub provides optional weights, not executable model code. Empty sources means
    random initialization with no network request. Both directions are independently optional.
    """
    if not sources:
        return []
    if set(sources) - {"g_ab", "g_ba"}:
        raise ValueError("Hugging Face generator keys must be g_ab and/or g_ba")
    from huggingface_hub import hf_hub_download, model_info
    from safetensors.torch import load_file
    records = []
    for name, generator in zip(("g_ab", "g_ba"), generators):
        if name not in sources:
            continue
        entry = sources[name]
        if not entry.get("repo_id") or not entry.get("filename", "").endswith(".safetensors"):
            raise ValueError("Each Hugging Face source needs repo_id and a .safetensors filename")
        revision = model_info(entry["repo_id"], revision=entry.get("revision", "main"), token=hf_token).sha
        path = hf_hub_download(repo_id=entry["repo_id"], filename=entry["filename"],
                               revision=revision, token=hf_token)
        weights = load_file(path, device="cpu")
        generator.load_state_dict(weights, strict=True)
        records.append({"generator": name, "repo_id": entry["repo_id"],
                        "revision": revision, "filename": entry["filename"]})
    return records
