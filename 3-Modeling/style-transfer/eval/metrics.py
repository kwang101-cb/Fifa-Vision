"""Evaluate paired 960x540 frame manifests and anime references.

Each output row has image_path, input_path, clip_id, scene_index, timestamp_s,
and shot_type. Output frames are evaluated on the same pixel grid as inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F


def read_rgb(path):
    """Read an ordinary image or a lossless frame in archive.zip::member.png."""
    value = str(path)
    if "::" in value:
        archive, member = value.rsplit("::", 1)
        with zipfile.ZipFile(archive) as container, container.open(member) as stream, Image.open(stream) as image:
            return image.convert("RGB")
    with Image.open(value) as image:
        return image.convert("RGB")


def polynomial_kid(first: torch.Tensor, second: torch.Tensor) -> float | None:
    first, second = first.float().cpu(), second.float().cpu()
    n, m = len(first), len(second)
    if min(n, m) < 2:
        return None
    dimension = first.shape[1]
    xx = (first @ first.T / dimension + 1).pow(3)
    yy = (second @ second.T / dimension + 1).pow(3)
    xy = (first @ second.T / dimension + 1).pow(3)
    return float((xx.sum() - xx.diag().sum()) / (n * (n - 1))
                 + (yy.sum() - yy.diag().sum()) / (m * (m - 1)) - 2 * xy.mean())


def sample_by_flow(image: torch.Tensor, backward_flow: torch.Tensor) -> torch.Tensor:
    """Sample a source image using destination-to-source flow, in pixel units."""
    _, _, height, width = image.shape
    y, x = torch.meshgrid(torch.arange(height, device=image.device),
                          torch.arange(width, device=image.device), indexing="ij")
    grid = torch.stack((x, y), dim=-1).float()[None] + backward_flow.permute(0, 2, 3, 1)
    grid[..., 0] = 2 * grid[..., 0] / max(width - 1, 1) - 1
    grid[..., 1] = 2 * grid[..., 1] / max(height - 1, 1) - 1
    return F.grid_sample(image, grid, align_corners=True, padding_mode="zeros")


def pose_counts(source, output, threshold: float = .1) -> tuple[int, int]:
    boxes_a, boxes_b = source.boxes.xyxy.cpu().numpy(), output.boxes.xyxy.cpu().numpy()
    if len(boxes_a) == 0 or source.keypoints is None:
        return 0, 0
    points_a = source.keypoints.xy.cpu().numpy()
    visible = source.keypoints.conf.cpu().numpy() >= .3
    total = int(visible.sum())
    if len(boxes_b) == 0 or output.keypoints is None:
        return 0, total
    from scipy.optimize import linear_sum_assignment
    intersections = np.maximum(0, np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
                               - np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])).prod(axis=-1)
    area_a = (boxes_a[:, 2:] - boxes_a[:, :2]).prod(axis=-1)
    area_b = (boxes_b[:, 2:] - boxes_b[:, :2]).prod(axis=-1)
    iou = intersections / np.maximum(area_a[:, None] + area_b[None, :] - intersections, 1e-6)
    rows, columns = linear_sum_assignment(1 - iou)
    points_b = output.keypoints.xy.cpu().numpy()
    visible_b = output.keypoints.conf.cpu().numpy() >= .3
    correct = 0
    for row, column in zip(rows, columns):
        if iou[row, column] < .1:
            continue
        scale = np.max(boxes_a[row, 2:] - boxes_a[row, :2])
        close = np.linalg.norm(points_a[row] - points_b[column], axis=-1) <= threshold * scale
        correct += int((visible[row] & visible_b[column] & close).sum())
    return correct, total


class EvaluationModels:
    def __init__(self, device):
        import open_clip
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        from transformers import AutoImageProcessor, AutoModel
        from ultralytics import YOLO
        self.device = device
        self.clip, _, self.clip_transform = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai", device=device)
        self.clip.eval()
        self.dino_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small", token=False)
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small", token=False).to(device).eval()
        self.pose = YOLO("yolov8n-pose.pt")
        weights = Raft_Large_Weights.DEFAULT
        self.flow_transform = weights.transforms()
        self.raft = raft_large(weights=weights, progress=False).to(device).eval()

    def image(self, path: str) -> Image.Image:
        return read_rgb(path).resize((960, 540))

    @torch.inference_mode()
    def clip_features(self, paths: list[str]) -> torch.Tensor:
        results = []
        for start in range(0, len(paths), 16):
            batch = torch.stack([self.clip_transform(self.image(path)) for path in paths[start:start + 16]])
            features = self.clip.encode_image(batch.to(self.device)).float()
            results.append(F.normalize(features, dim=-1).cpu())
        return torch.cat(results)

    @torch.inference_mode()
    def dino_similarity(self, first: Image.Image, second: Image.Image) -> float:
        inputs = self.dino_processor([first.resize((518, 294)), second.resize((518, 294))],
                                     do_resize=False, do_center_crop=False, return_tensors="pt")
        features = self.dino(**inputs.to(self.device)).last_hidden_state[:, 1:]
        return float(F.cosine_similarity(features[0], features[1], dim=-1).mean())

    @torch.inference_mode()
    def warping_errors(self, input_a: Image.Image, input_b: Image.Image,
                       output_a: Image.Image, output_b: Image.Image, cache_key=None) -> tuple[float, float]:
        def tensor(image):
            return torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float()[None].to(self.device) / 255
        first, second = tensor(input_a), tensor(input_b)
        cached = getattr(self, "_last_flow", None)
        if cache_key is not None and cached is not None and cached[0] == cache_key:
            _, backward, valid = cached
        else:
            # RAFT requires dimensions divisible by 8. Crop the padded flow back.
            first_padded, second_padded = F.pad(first, (0, 0, 0, 4)), F.pad(second, (0, 0, 0, 4))
            a, b = self.flow_transform(first_padded, second_padded)
            forward = self.raft(a, b)[-1][..., :540, :960]
            backward = self.raft(b, a)[-1][..., :540, :960]
            forward_at_previous = sample_by_flow(forward, backward)
            residual = (backward + forward_at_previous).norm(dim=1, keepdim=True)
            valid = residual < .01 * (backward.square().sum(1, keepdim=True)
                                      + forward_at_previous.square().sum(1, keepdim=True)) + .5
            ones = torch.ones_like(first[:, :1])
            valid = valid & (sample_by_flow(ones, backward) > .999)
            if cache_key is not None:
                # One source pair only: reuse across methods without retaining a full video on GPU.
                self._last_flow = (cache_key, backward, valid)
        denominator = (valid.sum() * 3).clamp_min(1)
        def error(previous, following):
            return float(((sample_by_flow(previous, backward) - following).abs() * valid).sum() / denominator)
        return error(first, second), error(tensor(output_a), tensor(output_b))


def evaluate_frames(outputs: pd.DataFrame, reference: pd.DataFrame, device, destination: Path,
                    models=None) -> dict:
    from cleanfid import fid
    models = models if models is not None else EvaluationModels(device)
    outputs = outputs.reset_index(drop=True).copy()
    output_features = models.clip_features(outputs.image_path.tolist())
    reference_features = models.clip_features(reference.image_path.tolist())
    for index, row in outputs.iterrows():
        source, generated = models.image(row.input_path), models.image(row.image_path)
        outputs.loc[index, "dino_similarity"] = models.dino_similarity(source, generated)
        poses = models.pose.predict([np.array(source)[:, :, ::-1], np.array(generated)[:, :, ::-1]],
                                    device=str(device), verbose=False)
        correct, count = pose_counts(poses[0], poses[1])
        outputs.loc[index, "pose_correct"], outputs.loc[index, "pose_count"] = correct, count
    result = {}
    groups = {"overall": outputs.index.tolist()}
    groups.update({str(label): group.index.tolist() for label, group in outputs.groupby("shot_type")})
    pair_errors = {}
    for name, indices in groups.items():
        selected = outputs.loc[indices]
        count = int(selected.pose_count.sum())
        reference_subset = reference if name == "overall" else reference.loc[reference.shot_type == name]
        reference_indices = reference.index.get_indexer(reference_subset.index)
        entry = {"clip_kid": polynomial_kid(output_features[indices], reference_features[reference_indices]),
                 "dino_similarity": float(selected.dino_similarity.mean()),
                 "pose_pck_0.1": float(selected.pose_correct.sum() / count) if count else None,
                 "pose_keypoints": count, "frames": len(selected)}
        if min(len(selected), len(reference_subset)) >= 2:
            with tempfile.TemporaryDirectory(prefix="s2a-kid-") as temporary:
                first_dir, second_dir = Path(temporary) / "outputs", Path(temporary) / "reference"
                first_dir.mkdir(); second_dir.mkdir()
                for directory, paths in ((first_dir, selected.image_path), (second_dir, reference_subset.image_path)):
                    for index, path in enumerate(paths):
                        models.image(path).save(directory / f"{index:06d}.png")
                # clean-fid 0.1.35 configures subset sampling inside kernel_distance;
                # compute_kid does not accept num_subsets or max_subset_size.
                entry["kid"] = float(fid.compute_kid(str(first_dir), str(second_dir), device=device,
                    num_workers=0, batch_size=16, use_dataparallel=False))
        flow_errors, source_errors = [], []
        for _, clip in selected.groupby(["clip_id", "scene_index"]):
            records = clip.sort_values("timestamp_s").to_dict("records")
            for previous, following in zip(records, records[1:]):
                key = (previous["image_path"], following["image_path"])
                if key not in pair_errors:
                    pair_errors[key] = models.warping_errors(models.image(previous["input_path"]),
                        models.image(following["input_path"]), models.image(previous["image_path"]),
                        models.image(following["image_path"]))
                a, b = pair_errors[key]
                source_errors.append(a); flow_errors.append(b)
        entry["input_warping_error"] = float(np.mean(source_errors)) if source_errors else None
        entry["output_warping_error"] = float(np.mean(flow_errors)) if flow_errors else None
        result[name] = entry
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def baseline_evaluation(data, config: dict, device) -> dict:
    from s2a.runtime import atomic_json, config_hash, manifest, tracked_run
    ready = json.loads((data.prepared / "READY.json").read_text())
    signature = config_hash({"revision": 2, "dataset": ready["fingerprint"],
                             "frames_per_eval_clip": config.get("frames_per_eval_clip", 4)})
    cached = data.prepared / "BASELINES_META.json"
    if cached.is_file() and (data.prepared / "BASELINES.json").is_file():
        if json.loads(cached.read_text()).get("signature") == signature:
            print("Reusing baseline metrics for the matching prepared dataset.", flush=True)
            return json.loads((data.prepared / "BASELINES.json").read_text())
    source = manifest(data.prepared, "testA")
    reference = manifest(data.prepared, "testB")
    # Each baseline uses the identical fixed sample from every held-out clip.
    source = source.groupby("clip_id", group_keys=False).head(config.get("frames_per_eval_clip", 4))
    results = {}
    with tracked_run(data, "evaluation", config, "identity-and-cartoon-baselines") as (mlflow, output):
        models = EvaluationModels(device)
        for method in ("identity", "cartoon"):
            print(json.dumps({"event": "baseline_started", "method": method, "frames": len(source)}), flush=True)
            rows = []
            directory = output / method
            directory.mkdir()
            for index, row in enumerate(source.to_dict("records")):
                pixels = np.array(Image.open(row["image_path"]).convert("RGB").resize((960, 540)))
                if method == "cartoon":
                    smooth = cv2.bilateralFilter(pixels, 9, 80, 80)
                    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
                    edges = cv2.adaptiveThreshold(cv2.medianBlur(gray, 7), 255,
                        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
                    pixels = cv2.bitwise_and(smooth, smooth, mask=edges)
                path = directory / f"{index:06d}.png"
                Image.fromarray(pixels).save(path)
                rows.append({**row, "input_path": row["image_path"], "image_path": str(path)})
            result = evaluate_frames(pd.DataFrame(rows), reference, device, directory / "metrics.json", models=models)
            results[method] = result
            mlflow.log_artifact(str(directory / "metrics.json"), method)
            mlflow.log_metrics({f"{method}_{key}": value for key, value in result["overall"].items()
                                if isinstance(value, (int, float))})
        atomic_json(data.prepared / "BASELINES.json", results)
        atomic_json(cached, {"signature": signature})
    return results
