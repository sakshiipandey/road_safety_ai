"""
ROADGUARD AI (Version 1.0) — Computer Vision Upload Validation, Privacy Stripping & Preprocessing.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps

from config import settings


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails type, size, or integrity checks."""


def validate_and_sanitize_image(
    file_bytes: bytes,
    filename: str,
) -> Tuple[Image.Image, bytes]:
    """
    Validate file extension, byte size, and decode image cleanly.
    Strips all EXIF/GPS/device metadata by reconstructing an RGB buffer for privacy.
    """
    if not file_bytes:
        raise ImageValidationError("Uploaded image file is empty.")

    if len(file_bytes) > settings.MAX_IMAGE_SIZE_BYTES:
        max_mb = settings.MAX_IMAGE_SIZE_BYTES / (1024 * 1024)
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {max_mb:.1f} MB."
        )

    ext = Path(filename or "").suffix.lower()
    if ext not in settings.ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported image extension '{ext}'. Allowed: {', '.join(settings.ALLOWED_IMAGE_EXTENSIONS)}"
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            rgb_image = oriented.convert("RGB")
    except Exception as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc

    # Re-encode without EXIF/metadata to ensure privacy-conscious storage
    clean_buf = io.BytesIO()
    rgb_image.save(clean_buf, format="PNG")
    return rgb_image, clean_buf.getvalue()


def preprocess_for_analysis(image: Image.Image, target_size: Tuple[int, int] = (480, 360)) -> np.ndarray:
    """Resize and convert PIL RGB image into a float32 RGB array [0, 1]."""
    resized = image.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr
