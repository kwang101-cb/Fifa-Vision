# Evaluation harness

`metrics.py` implements KID/CLIP-KID, pose PCK@0.1, DINOv2 similarity, and masked RAFT warping
error at 960x540, overall and by shot type. The preparation job runs identity and cartoon-filter
baselines. `contact_sheet.py` generates the fixed-frame grids used by both training tracks.

Video comparison rendering belongs to the later clip-inference stage.
