"""CycleGAN training using the pinned upstream ResNet-9 and PatchGAN architectures."""

from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from eval.contact_sheet import contact_sheet
from s2a.runtime import (atomic_json, benchmark_result, capture_rng_state, manifest,
                         restore_rng_state, save_checkpoint, seed_everything, tracked_run)


def vendor_networks(artifacts: Path, ref: str):
    checkout = artifacts / "vendor" / "pytorch-CycleGAN-and-pix2pix"
    lock_path = artifacts / "vendor" / "cyclegan_lock.json"
    checkout.parent.mkdir(parents=True, exist_ok=True)
    if not checkout.exists():
        subprocess.run(["git", "clone", "https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix.git",
                        str(checkout)], check=True, capture_output=True, text=True)
    if lock_path.exists():
        revision = json.loads(lock_path.read_text())["revision"]
        if ref not in {"master", revision}:
            raise ValueError("Requested vendor revision differs from the saved lock. Use a new vendor directory.")
    else:
        revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", ref], text=True).strip()
        atomic_json(lock_path, {"repository": "junyanz/pytorch-CycleGAN-and-pix2pix", "revision": revision})
    subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", revision], check=True,
                   capture_output=True, text=True)
    spec = importlib.util.spec_from_file_location("s2a_upstream_networks", checkout / "models" / "networks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, revision, lock_path


class UnpairedFrames(Dataset):
    def __init__(self, first: pd.DataFrame, second: pd.DataFrame, size: int):
        self.first = first.image_path.tolist()
        self.second = second.image_path.tolist()
        self.transform = transforms.Compose([
            transforms.Resize((540, 960)), transforms.RandomCrop(size), transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), transforms.Normalize((.5,) * 3, (.5,) * 3),
        ])

    def __len__(self):
        return max(len(self.first), len(self.second))

    def __getitem__(self, index):
        paths = self.first[index % len(self.first)], random.choice(self.second)
        tensors = []
        for path in paths:
            with Image.open(path) as image:
                tensors.append(self.transform(image.convert("RGB")))
        return tuple(tensors)


class ImagePool:
    def __init__(self, size: int):
        self.size = size
        self.images = []

    def query(self, images):
        output = []
        for image in images.detach():
            image = image[None]
            if self.size == 0:
                output.append(image)
            elif len(self.images) < self.size:
                self.images.append(image.clone())
                output.append(image)
            elif random.random() > .5:
                index = random.randrange(self.size)
                output.append(self.images[index].clone())
                self.images[index] = image.clone()
            else:
                output.append(image)
        return torch.cat(output)


@torch.inference_mode()
def sample_generator(generator, frames: pd.DataFrame, directory: Path, device) -> pd.DataFrame:
    directory.mkdir(parents=True, exist_ok=True)
    was_training = generator.training
    generator.eval()
    rows = []
    transform = transforms.Compose([transforms.Resize((540, 960)), transforms.ToTensor(),
                                    transforms.Normalize((.5,) * 3, (.5,) * 3)])
    for index, row in enumerate(frames.to_dict("records")):
        with Image.open(row["image_path"]) as image:
            tensor = transform(image.convert("RGB"))[None].to(device)
        # ResNet's two downsampling stages need multiples of four. Pad 540x960 directly.
        generated = generator(tensor)[0].float().clamp(-1, 1)
        pixels = ((generated.cpu().permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)
        path = directory / f"{index:04d}.png"
        Image.fromarray(pixels).save(path)
        rows.append({**row, "input_path": row["image_path"], "image_path": str(path)})
    generator.train(was_training)
    return pd.DataFrame(rows)


def train_cyclegan(data, config: dict, device, mode: str = "benchmark", resume: str = "") -> dict:
    if mode not in {"benchmark", "train"}:
        raise ValueError("CycleGAN mode must be benchmark or train")
    seed_everything(config["seed"])
    options = config["image_baseline"]
    dataset = UnpairedFrames(manifest(data.prepared, "trainA"), manifest(data.prepared, "trainB"), options["crop_size"])
    fixed = manifest(data.prepared, "testA").sample(n=16, random_state=config["seed"])
    with tracked_run(data, "cyclegan", config, f"cyclegan-{mode}") as (mlflow, output):
        networks, revision, lock_path = vendor_networks(data.artifacts, config["vendor_ref"])
        mlflow.log_param("vendor_revision", revision)
        mlflow.log_artifact(str(lock_path))
        generators = [networks.define_G(3, 3, 64, "resnet_9blocks", norm="instance", use_dropout=False,
                                        init_type="normal", init_gain=.02, gpu_ids=[]).to(device) for _ in range(2)]
        discriminators = [networks.define_D(3, 64, "basic", norm="instance", init_type="normal",
                                            init_gain=.02, gpu_ids=[]).to(device) for _ in range(2)]
        g_ab, g_ba = generators
        d_a, d_b = discriminators
        optimizer_g = torch.optim.Adam(itertools.chain(g_ab.parameters(), g_ba.parameters()), lr=2e-4, betas=(.5, .999))
        optimizer_d = torch.optim.Adam(itertools.chain(d_a.parameters(), d_b.parameters()), lr=2e-4, betas=(.5, .999))
        l1, mse = nn.L1Loss(), nn.MSELoss()
        pool_a, pool_b = ImagePool(options["pool_size"]), ImagePool(options["pool_size"])
        step, first_epoch, resume_batch, resume_rng = 0, 0, 0, None
        if resume:
            state = torch.load(resume, map_location=device, weights_only=False)
            if state["vendor_revision"] != revision:
                raise ValueError("Checkpoint and vendor architecture revisions differ")
            for name, model in zip(("g_ab", "g_ba", "d_a", "d_b"), generators + discriminators):
                model.load_state_dict(state[name])
            optimizer_g.load_state_dict(state["optimizer_g"])
            optimizer_d.load_state_dict(state["optimizer_d"])
            step, first_epoch, resume_batch = state["step"], state["epoch"], state["next_batch"]
            pool_a.images = state.get("pool_a", [])
            pool_b.images = state.get("pool_b", [])
            resume_rng = state.get("rng")
        target_steps = len(dataset) * (options["n_epochs"] + options["n_epochs_decay"])
        start_step, started = step, time.perf_counter()
        stop_reason = "epochs_complete"
        result = {}
        checkpoint = output / "checkpoints" / "latest.pt"

        def save(epoch, next_batch):
            save_checkpoint(checkpoint, {
                **{name: model.state_dict() for name, model in zip(("g_ab", "g_ba", "d_a", "d_b"), generators + discriminators)},
                "optimizer_g": optimizer_g.state_dict(), "optimizer_d": optimizer_d.state_dict(),
                "step": step, "epoch": epoch, "next_batch": next_batch, "vendor_revision": revision,
                "config": config, "pool_a": pool_a.images, "pool_b": pool_b.images,
                "rng": capture_rng_state(),
            })
            mlflow.set_tag("checkpoint_path", str(checkpoint))

        for epoch in range(first_epoch, options["n_epochs"] + options["n_epochs_decay"]):
            seed_everything(config["seed"] + epoch)
            generator = torch.Generator().manual_seed(config["seed"] + epoch)
            order = torch.randperm(len(dataset), generator=generator).tolist()
            offset = resume_batch if epoch == first_epoch else 0
            loader = DataLoader(dataset, batch_size=1, sampler=order[offset:], generator=generator, num_workers=0)
            if epoch == first_epoch and resume_rng is not None:
                restore_rng_state(resume_rng)
            decay = 1 - max(0, epoch - options["n_epochs"]) / max(1, options["n_epochs_decay"])
            for optimizer in (optimizer_g, optimizer_d):
                for group in optimizer.param_groups:
                    group["lr"] = 2e-4 * decay
            for batch_index, (real_a, real_b) in enumerate(loader, start=offset):
                real_a, real_b = real_a.to(device), real_b.to(device)
                for discriminator in discriminators:
                    discriminator.requires_grad_(False)
                optimizer_g.zero_grad(set_to_none=True)
                fake_b, fake_a = g_ab(real_a), g_ba(real_b)
                pred_b, pred_a = d_b(fake_b), d_a(fake_a)
                gan = mse(pred_b, torch.ones_like(pred_b)) + mse(pred_a, torch.ones_like(pred_a))
                cycle = options["lambda_A"] * l1(g_ba(fake_b), real_a) + options["lambda_B"] * l1(g_ab(fake_a), real_b)
                identity = options["lambda_identity"] * (options["lambda_B"] * l1(g_ab(real_b), real_b)
                                                             + options["lambda_A"] * l1(g_ba(real_a), real_a))
                loss_g = gan + cycle + identity
                if not torch.isfinite(loss_g):
                    raise FloatingPointError(f"Non-finite CycleGAN generator loss at step {step}")
                loss_g.backward()
                optimizer_g.step()
                for discriminator in discriminators:
                    discriminator.requires_grad_(True)
                optimizer_d.zero_grad(set_to_none=True)
                losses_d = []
                for discriminator, real, fake in ((d_a, real_a, pool_a.query(fake_a)), (d_b, real_b, pool_b.query(fake_b))):
                    positive, negative = discriminator(real), discriminator(fake)
                    losses_d.append(.5 * (mse(positive, torch.ones_like(positive)) + mse(negative, torch.zeros_like(negative))))
                loss_d = sum(losses_d)
                if not torch.isfinite(loss_d):
                    raise FloatingPointError(f"Non-finite CycleGAN discriminator loss at step {step}")
                loss_d.backward()
                optimizer_d.step()
                step += 1
                if step % config["log_every"] == 0:
                    mlflow.log_metrics({"generator_loss": float(loss_g.detach()), "discriminator_loss": float(loss_d.detach()),
                                        "cycle_loss": float(cycle.detach()), "identity_loss": float(identity.detach()),
                                        "learning_rate": optimizer_g.param_groups[0]["lr"]}, step=step)
                if step % config["checkpoint_every"] == 0:
                    save(epoch, batch_index + 1)
                completed = step - start_step
                if completed == config["benchmark_steps"]:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        mlflow.log_metric("peak_gpu_bytes", torch.cuda.max_memory_allocated(device))
                    result = benchmark_result(mlflow, completed, time.perf_counter() - started, target_steps - start_step)
                    if mode == "benchmark" or (result["projected_wall_seconds"] > 7200 and not config["allow_long_run"]):
                        stop_reason = "benchmark_complete" if mode == "benchmark" else "long_run_approval_required"
                        save(epoch, batch_index + 1)
                        break
                if time.perf_counter() - started >= config["max_run_seconds"]:
                    stop_reason = "time_budget_reached"
                    save(epoch, batch_index + 1)
                    break
            else:
                save(epoch + 1, 0)
                if (epoch + 1) % 10 == 0:
                    snapshot = checkpoint.with_name(f"epoch_{epoch + 1:03d}.pt")
                    snapshot.write_bytes(checkpoint.read_bytes())
                    samples = sample_generator(g_ab, fixed, output / f"epoch_{epoch + 1:03d}", device)
                    contact_sheet(samples.image_path.tolist(), output / f"epoch_{epoch + 1:03d}.png")
                    mlflow.log_artifact(str(output / f"epoch_{epoch + 1:03d}.png"), "samples")
                continue
            break
        if not result and step > start_step:
            result = benchmark_result(mlflow, step - start_step, time.perf_counter() - started, target_steps - start_step)
        samples = sample_generator(g_ab, fixed, output / "samples", device)
        samples.to_csv(output / "samples.csv", index=False)
        contact_sheet(samples.image_path.tolist(), output / "samples.png")
        mlflow.log_artifact(str(output / "samples.png"))
        result.update({"status": stop_reason, "step": step, "checkpoint": str(checkpoint),
                       "samples": str(output / "samples.csv"), "run_id": mlflow.active_run().info.run_id})
        atomic_json(output / "result.json", result)
        mlflow.log_artifact(str(output / "result.json"))
        return result
