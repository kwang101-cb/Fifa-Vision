"""Anime still filtering. Temporal extraction keeps held frames."""

import imagehash
import numpy as np
from PIL import Image

from data_prep.hashes import HashIndex


class AnimeFilter:
    def __init__(self, device: str, threshold: int = 4):
        import easyocr
        self.ocr = easyocr.Reader(["en"], gpu=device.startswith("cuda"), verbose=False)
        self.threshold = threshold
        self.hashes = HashIndex(threshold)

    def accept(self, image: Image.Image, deduplicate: bool = True) -> bool:
        return self.accept_batch([image], deduplicate=deduplicate)[0][0]

    def accept_batch(self, images, deduplicate=True, batch_size=16, limit=None):
        """Batch GPU OCR; preserve source order and the exact <=4 Hamming rule."""
        digests = [int(str(imagehash.phash(image)), 16) for image in images]
        candidates = [index for index, digest in enumerate(digests)
                      if not deduplicate or not self.hashes.contains(digest)]
        results = [(False, f"{digest:016x}") for digest in digests]
        if not candidates:
            return results
        bottoms = [np.asarray(images[index])[int(images[index].height * .8):] for index in candidates]
        texts = self.ocr.readtext_batched(bottoms, batch_size=batch_size, canvas_size=960)
        accepted = 0
        for index, detections in zip(candidates, texts):
            if limit is not None and accepted >= limit:
                break
            digest = digests[index]
            if any(confidence >= .4 for _, _, confidence in detections):
                continue
            if deduplicate and self.hashes.contains(digest):
                continue
            if deduplicate:
                self.hashes.add(digest)
            results[index] = (True, f"{digest:016x}")
            accepted += 1
        return results

    def restore_hashes(self, records):
        for row in records:
            self.hashes.add(int(row["perceptual_hash"], 16))


def training_source(kind: str) -> bool:
    # Compilations can contain footage from the full episodes reserved for evaluation.
    return kind == "clip" or kind in {"pv", "pv_film", "trailer", "trailer_film"}
