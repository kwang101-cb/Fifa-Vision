"""Download owner-selected Part 1 windows, record provenance, and verify Volume uploads."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import parse_qs, urlparse


PROJECT = Path(__file__).resolve().parent
REPOSITORY = PROJECT.parents[1]
VOLUME = "/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/user_inputs/action_shots/part_1"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def seconds(value):
    result = 0
    for token in value.split(":"):
        result = result * 60 + int(token)
    return result


def read_windows(path, part=1):
    rows, url, active = [], None, False
    pattern = r"(\d{1,2}:\d{2}(?::\d{2})?)\s*[-–]\s*(\d{1,2}:\d{2}(?::\d{2})?)"
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip().lstrip("# ")
        heading = re.fullmatch(r"Part\s+(\d+)\s*", line, re.I)
        if heading:
            active = int(heading[1]) == part
            url = None
            continue
        if not active or not line:
            continue
        if line.startswith("https://"):
            parsed = urlparse(line)
            video_id = parse_qs(parsed.query).get("v", [""])[0]
            if parsed.hostname not in {"www.youtube.com", "youtube.com"} or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
                raise ValueError(f"Unsupported source URL on line {number}")
            url = line
            continue
        match = re.fullmatch(pattern, line)
        if not match or url is None:
            raise ValueError(f"Unrecognized window/source on line {number}: {line}")
        start, end = seconds(match[1]), seconds(match[2])
        if end <= start:
            raise ValueError(f"End must follow start on line {number}")
        video_id = parse_qs(urlparse(url).query)["v"][0]
        clip_id = f"part{part}_{len(rows) + 1:03d}_{video_id}_{start:06d}_{end:06d}"
        rows.append({"clip_id": clip_id, "video_id": video_id, "source_url": url,
                     "source_start_s": start, "source_end_s": end, "requested_duration_s": end - start,
                     "filename": clip_id + ".mp4", "manual_line": number,
                     "score_in_aggregate": True, "overlap_with": ""})
    if not rows:
        raise ValueError(f"No Part {part} windows found")
    for row in rows:
        # Retain every requested clip. Score contained windows only through their larger window.
        covering = [other for other in rows if other is not row and other["video_id"] == row["video_id"]
                    and other["source_start_s"] <= row["source_start_s"]
                    and other["source_end_s"] >= row["source_end_s"]
                    and (other["requested_duration_s"] > row["requested_duration_s"]
                         or other["clip_id"] < row["clip_id"])]
        if covering:
            row["score_in_aggregate"] = False
            row["overlap_with"] = max(covering, key=lambda r: r["requested_duration_s"])["clip_id"]
    return rows


def probe(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                            capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    video = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
    numerator, denominator = map(int, video["avg_frame_rate"].split("/"))
    return {"duration_s": float(video.get("duration", info["format"]["duration"])),
            "fps": numerator / denominator, "fps_ratio": video["avg_frame_rate"],
            "width": video["width"], "height": video["height"], "codec": video["codec_name"],
            "frames": int(video.get("nb_frames", 0)),
            "has_audio": any(s["codec_type"] == "audio" for s in info["streams"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "manual_youtube_clips.md")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "RawData/action_shots")
    parser.add_argument("--volume", default=VOLUME)
    parser.add_argument("--yt-dlp", default="yt-dlp")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cache = root / ".source_cache"
    cache.mkdir(exist_ok=True)
    ledger_path = PROJECT / "uploads/action_shots_part1_ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {"clips": {}, "events": []}
    rows = read_windows(args.manifest)
    ledger.update({"source_manifest": str(args.manifest), "source_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                   "output": str(root), "volume": args.volume, "profile": args.profile})

    def event(status, **details):
        item = {"time_utc": datetime.now(timezone.utc).isoformat(), "status": status, **details}
        ledger["events"].append(item)
        atomic_json(ledger_path, ledger)
        atomic_json(root / "transfer_ledger.json", ledger)
        print(json.dumps(item), flush=True)

    def cli(*arguments):
        result = subprocess.run(["databricks", *arguments, "--profile", args.profile], capture_output=True, text=True, timeout=600)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        return result.stdout

    cli("fs", "mkdir", "dbfs:" + args.volume)
    remote = {entry["name"]: entry.get("size", 0) for entry in json.loads(cli("fs", "ls", "dbfs:" + args.volume, "-o", "json"))}
    source_ids = list(dict.fromkeys(row["video_id"] for row in rows))
    for video_id in source_ids:
        selected = [row for row in rows if row["video_id"] == video_id]
        source = cache / f"{video_id}.mp4"
        metadata_path = cache / f"{video_id}.info.json"
        try:
            if not source.is_file() or not metadata_path.is_file():
                event("source_downloading", video_id=video_id, windows=len(selected))
                command = [args.yt_dlp, "--ignore-config", "--no-playlist", "--newline", "--retries", "2", "--fragment-retries", "2",
                           "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/b[height<=1080]",
                           "--merge-output-format", "mp4", "--write-info-json", "-o", str(cache / f"{video_id}.%(ext)s"), selected[0]["source_url"]]
                with (cache / f"{video_id}.download.log").open("w") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
                if result.returncode:
                    raise RuntimeError((cache / f"{video_id}.download.log").read_text()[-2000:])
            metadata = json.loads(metadata_path.read_text())
            source_info = probe(source)
            for row in selected:
                if row["source_end_s"] > source_info["duration_s"] + .2:
                    raise ValueError(f"Window {row['clip_id']} exceeds source duration")
                destination = root / row["filename"]
                previous = ledger["clips"].get(row["clip_id"], {})
                if not destination.is_file():
                    temporary = root / (row["clip_id"] + ".partial.mp4")
                    command = ["ffmpeg", "-y", "-v", "error", "-ss", str(row["source_start_s"]), "-i", str(source),
                               "-t", str(row["requested_duration_s"]), "-map", "0:v:0", "-map", "0:a:0?",
                               "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-threads", "4",
                               "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(temporary)]
                    subprocess.run(command, capture_output=True, text=True, check=True, timeout=300)
                    temporary.replace(destination)
                info = probe(destination)
                if abs(info["duration_s"] - row["requested_duration_s"]) > max(.1, 2 / info["fps"]):
                    raise ValueError(f"Unexpected trimmed duration for {row['clip_id']}: {info['duration_s']}")
                sha = hashlib.sha256(destination.read_bytes()).hexdigest()
                size = destination.stat().st_size
                record = {**row, **info, "local_path": str(destination), "volume_path": args.volume + "/" + row["filename"],
                          "sha256": sha, "bytes": size, "source_title": metadata.get("title", ""),
                          "uploader": metadata.get("uploader", ""), "source_fps": source_info["fps"], "purpose": "style_transfer_evaluation_only"}
                ledger["clips"][row["clip_id"]] = record
                event("clip_ready", clip_id=row["clip_id"], bytes=size)
                verified = previous.get("sha256") == sha and remote.get(row["filename"]) == size
                if not verified:
                    cli("fs", "cp", str(destination), "dbfs:" + record["volume_path"], "--overwrite")
                    listing = json.loads(cli("fs", "ls", "dbfs:" + args.volume, "-o", "json"))
                    remote = {entry["name"]: entry.get("size", 0) for entry in listing}
                if remote.get(row["filename"]) != size:
                    raise ValueError(f"Remote byte verification failed: {row['clip_id']}")
                record["uploaded_verified"] = True
                event("upload_verified", clip_id=row["clip_id"], bytes=size,
                      completed=sum(bool(r.get("uploaded_verified")) for r in ledger["clips"].values()), total=len(rows))
        except Exception as error:
            event("source_failed", video_id=video_id, error=str(error)[-2500:])
            continue
    ready = [ledger["clips"][row["clip_id"]] for row in rows if ledger["clips"].get(row["clip_id"], {}).get("uploaded_verified")]
    if ready:
        manifest_path = root / "manifest.csv"
        with manifest_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(ready[0]))
            writer.writeheader();writer.writerows(ready)
        cli("fs", "cp", str(manifest_path), "dbfs:" + args.volume + "/manifest.csv", "--overwrite")
        cli("fs", "cp", str(args.manifest), "dbfs:" + args.volume + "/manual_youtube_clips.md", "--overwrite")
    event("complete" if len(ready) == len(rows) else "incomplete", verified=len(ready), requested=len(rows))
    if len(ready) != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
