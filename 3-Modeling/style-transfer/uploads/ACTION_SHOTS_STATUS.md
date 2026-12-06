# Part 1 action-shot transfer status

Download/upload complete: **35/35 clips**, **289,071,405 bytes**.

Source definition: `manual_youtube_clips.md`, Part 1 only.
Local clips and manifest: `<repo>/RawData/action_shots/`.
Databricks: `/Volumes/kwang_serverless_stable_catalog/kwang_fifa_vision/style_transfer_artifacts/user_inputs/action_shots/part_1/`.

All remote sizes match local files. Local SHA-256 hashes, exact source windows, media metadata,
and transfer events are recorded in `action_shots_part1_ledger.json` and the copy under the local
clip directory. The source videos were downloaded once each and cached locally; only selected
windows were uploaded. Both overlapping requested windows were retained and marked in the CSV.

The collection contains FIFA 2022 footage and the supplied FOX Sports video labeled 2026.
Evaluation is continuous at 12 fps, with no new training. See `../ACTION_SHOTS.md` for execution.
