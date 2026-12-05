"""Resume anime uploads to the project's UC volume and maintain a local ledger.

Run from any directory with an explicitly selected Databricks CLI profile.
Only owner-supplied files already present in Raw_Data/anime are uploaded.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


PROJECT = Path(__file__).resolve().parent
REPOSITORY = PROJECT.parents[1]
DESTINATION = "/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/anime_raw_media"
FINAL_VIDEO = re.compile(r"^.+?__.+?__[A-Za-z0-9_-]{11}\.mp4$")


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cli(profile: str, *arguments: str) -> str:
    result = subprocess.run(
        ["databricks", *arguments, "--profile", profile],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip())
    return result.stdout


def remote_files(profile: str) -> dict[str, int]:
    entries = json.loads(cli(profile, "fs", "ls", f"dbfs:{DESTINATION}", "-o", "json"))
    return {entry["name"]: entry["size"] for entry in entries if not entry["is_directory"]}


def discover(source: Path, source_list: Path, ledger: dict, remote: dict[str, int]) -> list[Path]:
    files = ledger.setdefault("files", {})
    for line in source_list.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        series, video_id, channel, kind = (item.strip() for item in line.split("|"))
        name = f"{series}__{kind}__{video_id}.mp4"
        files.setdefault(name, {"status": "pending_download"}).update(
            {"series": series, "source_id": video_id, "channel": channel, "listed_source": True}
        )

    ready = []
    for path in sorted(source.glob("*.mp4")):
        if not FINAL_VIDEO.fullmatch(path.name):
            continue
        stat = path.stat()
        entry = files.setdefault(path.name, {})
        entry.update(
            {
                "local_path": str(path),
                "remote_path": f"{DESTINATION}/{path.name}",
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
        if remote.get(path.name) == stat.st_size and stat.st_size > 0:
            entry.update({"status": "uploaded", "verified_at": timestamp(), "remote_bytes": stat.st_size})
        elif stat.st_size == 0 or time.time() - stat.st_mtime < 10:
            entry["status"] = "pending_file_completion"
        else:
            if entry.get("status") != "failed":
                entry["status"] = "pending_upload"
            ready.append(path)

    for name, entry in files.items():
        if not (source / name).is_file() and entry.get("status") != "uploaded":
            entry["status"] = "pending_download"
    ledger["incomplete_files"] = sorted(
        path.name for path in source.iterdir()
        if path.is_file() and (".part" in path.name or path.suffix == ".ytdl")
    )
    ledger["updated_at"] = timestamp()
    return ready


def save(ledger: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    entries = ledger["files"]
    counts = {}
    for entry in entries.values():
        status = entry["status"]
        counts[status] = counts.get(status, 0) + 1
    ledger["counts"] = counts
    ledger["updated_at"] = timestamp()
    temporary = directory / "anime_upload_ledger.json.tmp"
    temporary.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    temporary.replace(directory / "anime_upload_ledger.json")

    lines = [
        "# Anime upload status", "", f"Updated {ledger['updated_at']}", "",
        f"Destination `{DESTINATION}`", "",
        f"Databricks profile `{ledger['profile']}`", "",
        "| Status | Files |", "|---|---:|",
        *[f"| {status} | {count} |" for status, count in sorted(counts.items())], "",
        "Uploaded entries have matching local and remote byte counts. SHA-256 values describe",
        "the local files read during this upload. Per-attempt results are in `anime_upload_ledger.json`.",
        "", "## Pending files", "",
    ]
    pending = [(name, entry) for name, entry in sorted(entries.items()) if entry["status"] != "uploaded"]
    lines.extend(f"- `{name}` — {entry['status']}" for name, entry in pending)
    if not pending:
        lines.append("All currently known files have uploaded.")
    lines.extend(["", "## Active download artifacts", ""])
    lines.extend(f"- `{name}`" for name in ledger["incomplete_files"])
    if not ledger["incomplete_files"]:
        lines.append("The current directory scan found no partial downloads.")
    temporary = directory / "UPLOAD_STATUS.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(directory / "UPLOAD_STATUS.md")


def upload(profile: str, path: Path) -> dict:
    initial = path.stat()
    with path.open("rb") as media:
        digest = hashlib.file_digest(media, "sha256").hexdigest()
    attempts = []
    for attempt in range(1, 4):
        event = {"started_at": timestamp(), "attempt": attempt}
        try:
            cli(profile, "fs", "cp", "--overwrite", str(path), f"dbfs:{DESTINATION}/{path.name}")
            current = path.stat()
            if (initial.st_size, initial.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
                raise RuntimeError("Local file changed during transfer. Rerun after download completes.")
            size = remote_files(profile).get(path.name)
            if size != initial.st_size:
                raise RuntimeError(f"Remote size {size} differs from local size {initial.st_size}.")
            event.update({"finished_at": timestamp(), "result": "uploaded"})
            attempts.append(event)
            return {
                "status": "uploaded", "sha256": digest, "remote_bytes": size,
                "verified_at": timestamp(), "attempts": attempts,
            }
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            event.update({"finished_at": timestamp(), "result": "failed", "error": str(error)})
            attempts.append(event)
            if attempt < 3:
                time.sleep(2 ** attempt)
    return {"status": "failed", "attempts": attempts}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scan-only", action="store_true", help="Refresh the ledger without uploading files.")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")
    source = REPOSITORY / "Raw_Data" / "anime"
    source_list = REPOSITORY / "Raw_Data" / "scripts" / "fetch_anime" / "sources.txt"
    directory = PROJECT / "uploads"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".anime_upload.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger_path = directory / "anime_upload_ledger.json"
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"files": {}}
        ledger.update({"profile": args.profile, "destination": DESTINATION, "source": str(source)})
        ready = discover(source, source_list, ledger, remote_files(args.profile))
        save(ledger, directory)
        print(f"Queued {len(ready)} files. Status counts {ledger['counts']}", flush=True)
        if args.scan_only:
            return 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(upload, args.profile, path): path for path in ready}
            for number, future in enumerate(as_completed(futures), start=1):
                path = futures[future]
                entry = ledger["files"][path.name]
                try:
                    result = future.result()
                except Exception as error:
                    result = {"status": "failed", "attempts": [{"finished_at": timestamp(), "error": str(error)}]}
                entry.setdefault("attempts", []).extend(result.pop("attempts"))
                entry.update(result)
                save(ledger, directory)
                print(f"{number}/{len(ready)} {entry['status']} {path.name}", flush=True)
        # Discover files completed by the downloader while this batch was uploading.
        discover(source, source_list, ledger, remote_files(args.profile))
        save(ledger, directory)
        print(f"Status counts {ledger['counts']}", flush=True)
        print(f"Local ledger {ledger_path}", flush=True)
        return int(any(entry["status"] == "failed" for entry in ledger["files"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
