from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def measure_quality(image: Image.Image) -> dict[str, float]:
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
    }


def measure_quality_path(path: Path) -> dict[str, float]:
    with Image.open(path) as image:
        return measure_quality(image)


def is_poor(sharpness: float, brightness: float, contrast: float, thresholds: dict) -> bool:
    if sharpness < float(thresholds["sharpness_min"]):
        return True
    if brightness < float(thresholds["brightness_min"]) or brightness > float(thresholds["brightness_max"]):
        return True
    if contrast < float(thresholds["contrast_min"]):
        return True
    return False
