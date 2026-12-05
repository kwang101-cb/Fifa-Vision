"""CLIP shot labels, effect-shot rejection, and distribution matching."""

import numpy as np
import pandas as pd
from PIL import Image
import torch


CLASSES = {
    "wide": "wide aerial shot of a soccer pitch",
    "medium": "medium shot of soccer players running",
    "closeup": "close-up of a soccer player",
    "crowd": "stadium crowd",
    "other": "studio, commentator, advertisement, graphic or replay wipe",
    "abstract": "abstract glowing effect, chess pieces, dark void with silhouette",
}


class ShotClassifier:
    def __init__(self, device: torch.device):
        import open_clip
        self.device = device
        self.model, _, self.transform = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device)
        self.model.eval()
        tokens = open_clip.get_tokenizer("ViT-L-14")(list(CLASSES.values())).to(device)
        with torch.inference_mode():
            features = self.model.encode_text(tokens)
            self.text_features = features / features.norm(dim=-1, keepdim=True)

    def label(self, paths: list[str], batch_size: int = 16) -> list[tuple[str, float]]:
        results = []
        names = list(CLASSES)
        with torch.inference_mode():
            for start in range(0, len(paths), batch_size):
                images = []
                for path in paths[start:start + batch_size]:
                    with Image.open(path) as image:
                        images.append(self.transform(image.convert("RGB")))
                features = self.model.encode_image(torch.stack(images).to(self.device))
                features = features / features.norm(dim=-1, keepdim=True)
                scores = (100 * features @ self.text_features.T).softmax(dim=-1)
                for row in scores.cpu():
                    index = row.argmax().item()
                    results.append((names[index], float(row[index])))
        return results


def balance_domains(real: pd.DataFrame, anime: pd.DataFrame, mix: dict, seed: int) -> tuple:
    total = min(len(real), len(anime), 6000)
    for label, fraction in mix.items():
        if fraction > 0 and min((real.shot_type == label).sum(), (anime.shot_type == label).sum()) == 0:
            raise ValueError(f"Both domains need examples of shot type {label!r}. "
                             "Inspect the saved histograms before changing the target mix.")
    if total < 20:
        raise ValueError("Shot-type coverage is insufficient for the configured distribution. "
                         "Inspect the saved histograms and add source frames or adjust the mix.")
    output = []
    for frame in (real, anime):
        samples = []
        for label, fraction in mix.items():
            count = int(total * fraction)
            if count:
                candidates = frame.loc[frame.shot_type == label]
                samples.append(candidates.sample(count, replace=count > len(candidates), random_state=seed))
        output.append(pd.concat(samples).sample(frac=1, random_state=seed).reset_index(drop=True))
    return tuple(output)
