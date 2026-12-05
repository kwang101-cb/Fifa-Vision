"""Anime still filtering. Temporal extraction keeps held frames."""

from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


class AnimeFilter:
    def __init__(self, device: str, threshold: int = 4):
        import easyocr
        self.ocr = easyocr.Reader(["en"], gpu=device.startswith("cuda"), verbose=False)
        self.threshold = threshold
        self.hashes: list[imagehash.ImageHash] = []

    def accept(self, image: Image.Image, deduplicate: bool = True) -> bool:
        array = np.array(image)
        bottom = array[int(array.shape[0] * .8):]
        if any(confidence >= .4 for _, _, confidence in self.ocr.readtext(bottom)):
            return False
        if deduplicate:
            digest = imagehash.phash(image)
            if any(digest - previous <= self.threshold for previous in self.hashes):
                return False
            self.hashes.append(digest)
        return True


def training_source(kind: str) -> bool:
    # Compilations can contain footage from the full episodes reserved for evaluation.
    return kind == "clip" or kind in {"pv", "pv_film", "trailer", "trailer_film"}
