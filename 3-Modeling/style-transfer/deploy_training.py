"""Deploy the project sources and saved GPU job using the selected CLI profile.

The generic Jobs API preserves GPU/environment fields when using an older CLI.
Use --run to submit the deployed pipeline after upload.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess


PROJECT = Path(__file__).resolve().parent
WORKSPACE = "/Workspace/k.wang@databricks.com/Fifa-Vision/StyleTransfer"
FULL_VOLUME = "kwang_serverless_stable_catalog.kwang_fifa_vision.style_transfer_artifacts"


def cli(profile: str, *arguments: str) -> str:
    result = subprocess.run(["databricks", *arguments, "--profile", profile],
                            capture_output=True, text=True, timeout=1800)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip())
    return result.stdout


def api(profile: str, method: str, endpoint: str, body: dict | None = None) -> dict:
    arguments = ["api", method, endpoint]
    if body is not None:
        arguments.extend(["--json", json.dumps(body)])
    output = cli(profile, *arguments, "-o", "json")
    return json.loads(output) if output.strip() else {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--submission-key", default="soccer2anime-pilot-v1")
    args = parser.parse_args()
    try:
        api(args.profile, "get", f"/api/2.1/unity-catalog/volumes/{FULL_VOLUME}")
    except RuntimeError as error:
        if not any(text in str(error).lower() for text in ("does not exist", "resource_does_not_exist", "not_found")):
            raise
        api(args.profile, "post", "/api/2.1/unity-catalog/volumes", {
            "catalog_name": "kwang_serverless_stable_catalog", "schema_name": "kwang_fifa_vision",
            "name": "style_transfer_artifacts", "volume_type": "MANAGED",
            "comment": "Private prepared frames, manifests, training checkpoints, and evaluation outputs.",
        })
    cli(args.profile, "workspace", "mkdirs", f"{WORKSPACE}/experiments")
    files = []
    for directory in ("s2a", "data_prep", "eval", "track_a_cyclegan", "track_b_diffusers", "configs", "notebooks", "jobs"):
        files.extend(path for path in (PROJECT / directory).rglob("*")
                     if path.is_file() and path.suffix in {".py", ".yaml", ".json", ".md"})
    files.extend(PROJECT / name for name in ("README.md", "WriteUp.md", "PresentationNotes.md", "PROGRESS.md", "EVALUATION.md", "requirements.txt"))
    files.extend(PROJECT / name for name in ("ACTION_SHOTS.md", "manual_youtube_clips.md", "sync_action_shots.py")
                 if (PROJECT / name).is_file())
    created = {WORKSPACE, f"{WORKSPACE}/experiments"}
    for path in sorted(files):
        relative = path.relative_to(PROJECT)
        target = f"{WORKSPACE}/{relative.as_posix()}"
        if relative.parts[0] == "notebooks" and path.stem in {"cycle_gan_scaffold", "diffusion_scaffold"}:
            target = f"{WORKSPACE}/{path.name}"
        parent = str(Path(target).parent)
        if parent not in created:
            cli(args.profile, "workspace", "mkdirs", parent)
            created.add(parent)
        is_notebook = relative.parts[0] == "notebooks" and path.suffix == ".py"
        if is_notebook:
            target = target.removesuffix(".py")
            options = ["--format", "SOURCE", "--language", "PYTHON"]
        else:
            options = ["--format", "RAW"]
        cli(args.profile, "workspace", "import", target, "--file", str(path), *options, "--overwrite")
    settings = json.loads((PROJECT / "jobs/training.json").read_text())
    candidates = api(args.profile, "get", "/api/2.2/jobs/list", {"name": settings["name"], "limit": 100}).get("jobs", [])
    matching = [job for job in candidates if job["settings"].get("tags", {}).get("project") == "soccer2anime"]
    if len(matching) > 1:
        raise RuntimeError("Several soccer2anime training jobs have the same name. Resolve the duplicates before deploying.")
    job_id = matching[0]["job_id"] if matching else None

    def deploy():
        if job_id is None:
            return api(args.profile, "post", "/api/2.2/jobs/create", settings)["job_id"]
        api(args.profile, "post", "/api/2.2/jobs/reset", {"job_id": job_id, "new_settings": settings})
        return job_id

    fallback_reason = None
    try:
        job_id = deploy()
        environment = "databricks_ai_v6"
    except RuntimeError as error:
        if "Only custom base environments" not in str(error):
            raise
        # The user requested AI v6 where supported. Standard v6 uses the notebook's pip cell.
        settings["environments"][0]["spec"] = {"environment_version": "6"}
        fallback_reason = str(error)
        job_id = deploy()
        environment = "standard_v6"
    result = {"job_id": job_id, "environment": environment, "workspace": WORKSPACE,
              "profile": args.profile, "uploaded_files": len(files)}
    if fallback_reason:
        result["environment_fallback_reason"] = fallback_reason
    if args.run:
        run = api(args.profile, "post", "/api/2.2/jobs/run-now", {
            "job_id": job_id, "idempotency_token": args.submission_key,
            "job_parameters": {"run_mode": "benchmark", "allow_long_run": "false"},
        })
        result["run_id"] = run["run_id"]
    output = PROJECT / "artifacts" / "deployment.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
