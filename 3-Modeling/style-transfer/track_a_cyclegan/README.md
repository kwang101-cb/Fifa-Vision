# Track A — CycleGAN

`train.py` resolves and pins `junyanz/pytorch-CycleGAN-and-pix2pix` in the artifact volume,
loads its ResNet-9/PatchGAN architectures, and trains the image baseline with MLflow logging.
It saves optimizer, RNG, and image-pool state for checkpoint resume.

`temporal/` is reserved for the Phase 4 temporal-attention generator, 3D PatchGANs, flow loss,
and sliding-window inference.
