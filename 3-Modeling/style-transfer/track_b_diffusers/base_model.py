"""Resolve and load pinned SD1.5 weights in Diffusers or single-file format."""

import re


CONFIG_FILES = [
    "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
    "unet/config.json", "vae/config.json", "tokenizer/*", "feature_extractor/preprocessor_config.json",
]
REQUIRED_CONFIG_FILES = {
    "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
    "unet/config.json", "vae/config.json", "tokenizer/vocab.json", "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
}


def resolve_base_model(config, hf_token=False, previous=None):
    """Record both checkpoint and architecture/config revisions before downloading weights."""
    from huggingface_hub import model_info
    repo = config["base_model"]
    revision = config["base_model_revision"]
    if previous is not None:
        saved = previous["base_model_revision"]
        if re.fullmatch(r"[0-9a-f]{40}", revision) and revision != saved:
            raise ValueError("Checkpoint base-model revision differs from the selected model")
        revision = saved
        source = previous.get("base_model_source")
        if source:
            if source["repo_id"] != repo:
                raise ValueError("Checkpoint base-model repository differs from the selected model")
            if config.get("base_model_filename", source.get("filename")) != source.get("filename"):
                raise ValueError("Checkpoint base-model filename differs from the selected model")
            for config_key, source_key in (("base_model_config_repo", "config_repo_id"),
                                            ("base_model_config_revision", "config_revision")):
                requested = config.get(config_key)
                if requested and (config_key.endswith("repo") or re.fullmatch(r"[0-9a-f]{40}", requested)):
                    if requested != source.get(source_key):
                        raise ValueError("Checkpoint SD1.5 configuration differs from the selected model")
            return dict(source)
    info = model_info(repo, revision=revision, token=hf_token)
    files = {entry.rfilename for entry in info.siblings}
    packaging = config.get("base_model_format", "auto")
    filename = config.get("base_model_filename")
    if packaging == "auto":
        packaging = "diffusers" if "model_index.json" in files else "single_file"
    card = info.card_data or {}
    if hasattr(card, "to_dict"):
        card = card.to_dict()
    source = {"repo_id": repo, "revision": info.sha, "format": packaging,
              "license": card.get("license", "see model card")}
    if packaging == "diffusers":
        if "model_index.json" not in files:
            raise ValueError(f"{repo} has no model_index.json; configure single_file loading and a checkpoint filename")
    elif packaging == "single_file":
        if not filename or not filename.endswith(".safetensors") or filename not in files:
            raise ValueError(f"Select an existing .safetensors base_model_filename in {repo}")
        config_repo = config["base_model_config_repo"]
        config_info = model_info(config_repo, revision=config["base_model_config_revision"], token=hf_token)
        available_configs = {entry.rfilename for entry in config_info.siblings}
        missing = REQUIRED_CONFIG_FILES - available_configs
        if missing:
            raise ValueError(f"SD1.5 configuration repository is missing: {sorted(missing)}")
        source.update({"filename": filename, "config_repo_id": config_repo,
                       "config_revision": config_info.sha})
    else:
        raise ValueError("base_model_format must be auto, diffusers, or single_file")
    return source


def load_base_pipeline(source, dtype, hf_token=False):
    """Use the matching loader; a config snapshot supplies no additional base weights."""
    from diffusers import StableDiffusionPipeline
    from huggingface_hub import hf_hub_download, snapshot_download
    options = {"torch_dtype": dtype, "token": hf_token, "safety_checker": None,
               "feature_extractor": None, "requires_safety_checker": False}
    packaging = source.get("format", "diffusers")
    if packaging == "diffusers":
        return StableDiffusionPipeline.from_pretrained(source["repo_id"], revision=source["revision"], **options)
    if packaging != "single_file":
        raise ValueError(f"Unsupported base model format: {packaging}")
    # Resolve configs separately: a checkpoint commit must never be used as the revision
    # of a different repository. The local path also prevents implicit config guessing.
    config_path = snapshot_download(repo_id=source["config_repo_id"], revision=source["config_revision"],
                                    allow_patterns=CONFIG_FILES, token=hf_token)
    checkpoint = hf_hub_download(repo_id=source["repo_id"], revision=source["revision"],
                                 filename=source["filename"], token=hf_token)
    return StableDiffusionPipeline.from_single_file(checkpoint, config=config_path,
                                                    local_files_only=True, **options)
