# Data preparation

The shared preparation notebook runs these components on the supplied source media.

- `ingest.py`: PySceneDetect shot splitting, frame extraction, manifests, frozen match splits.
- `overlays.py`: static broadcast-overlay masks and overlay restoration.
- `anime.py`: subtitle OCR and held-frame deduplication for owner-supplied anime stills.
- `balance.py`: CLIP shot-type labels, effect-shot rejection, and domain balancing.

The evaluation harness computes bidirectional RAFT flow and occlusion masks. Persisted flow
datasets for temporal CycleGAN belong to the later temporal-training phase.

The source video policy is enforced outside this directory: only
`Raw_Data/preliminary_training/clips` is mirrored to the soccer UC volume. Never use or upload
the separate `Raw_Data/all_event_clips` collection. Completed anime MP4s are synchronized to
their separate UC volume as each download finishes. The local upload ledger records remaining files.
