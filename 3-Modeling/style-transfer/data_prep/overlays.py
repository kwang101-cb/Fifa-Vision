"""Static overlay masking and restoration."""

import cv2
import numpy as np


def overlay_mask(frames: list[np.ndarray]) -> np.ndarray:
    images = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames])
    mean = images.mean(axis=0).astype(np.uint8)
    stable = images.std(axis=0) < 5
    edges = cv2.Canny(mean, 80, 160) > 0
    height, width = mean.shape
    regions = np.zeros_like(mean)
    regions[:int(height * .20), :] = 1
    regions[int(height * .88):, :] = 1
    mask = (stable & edges & regions.astype(bool)).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 21), np.uint8))


def remove_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)


def restore_overlay(source: np.ndarray, stylized: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask[..., None] > 0, source, stylized)
