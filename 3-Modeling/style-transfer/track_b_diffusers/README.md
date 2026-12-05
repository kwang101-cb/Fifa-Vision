# Track B — Diffusers

`lora/train.py` trains SD1.5 attention LoRA weights from prepared captions with aspect buckets,
gradient accumulation, MLflow tracking, and checkpoint resume. Full training reads reviewed
stills, while pilot benchmarks use the filtered candidate manifest.

`image_pipeline.py` loads the learned style with pretrained lineart, depth, and pose ControlNets.
`video_animatediff.py` constructs the temporal pipeline with a motion adapter and FreeNoise.
Generated frames and model weights stay in the private artifact volume.
