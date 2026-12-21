"""Quality-aware, conservative image preprocessing for OncoLens."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


Technique = Literal["none", "clahe", "histogram_equalization", "denoise", "sharpen"]


@dataclass(frozen=True)
class ImageQuality:
    brightness: float
    contrast: float
    sharpness: float
    noise: float
    technique: Technique


def assess_quality(image_bgr: np.ndarray) -> ImageQuality:
    """Measure image quality and select an enhancement method."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    noise = float(
        cv2.Laplacian(
            gray - cv2.GaussianBlur(gray, (3, 3), 0),
            cv2.CV_64F
        ).var()
    )

    if brightness < 70 or brightness > 185 or contrast < 35:
        technique: Technique = "clahe"
    elif noise > 120:
        technique = "denoise"
    elif sharpness < 70:
        technique = "sharpen"
    else:
        technique = "none"

    return ImageQuality(brightness, contrast, sharpness, noise, technique)


def apply_adaptive_preprocessing(
    image_bgr: np.ndarray,
) -> tuple[np.ndarray, ImageQuality]:
    """Apply the selected preprocessing method."""
    quality = assess_quality(image_bgr)

    if quality.technique == "clahe":
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)

        result = cv2.cvtColor(
            cv2.merge((enhanced_l, a_channel, b_channel)),
            cv2.COLOR_LAB2BGR,
        )

    elif quality.technique == "histogram_equalization":
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    elif quality.technique == "denoise":
        result = cv2.GaussianBlur(image_bgr, (3, 3), 0)

    elif quality.technique == "sharpen":
        blurred = cv2.GaussianBlur(image_bgr, (0, 0), 1.2)
        result = cv2.addWeighted(image_bgr, 1.5, blurred, -0.5, 0)

    else:
        result = image_bgr.copy()

    return result, quality


def load_image(path: str, image_size: int = 224) -> np.ndarray:
    """Load, preprocess, resize, and convert an image to RGB."""
    image = cv2.imread(path)

    if image is None:
        raise ValueError(f"Could not read image: {path}")

    image, _ = apply_adaptive_preprocessing(image)
    image = cv2.resize(
        image,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA,
    )

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
