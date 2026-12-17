"""
ROADGUARD AI 2.0 — Computer Vision Image & Video Inference Coordinator.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict

from computer_vision.detector import RoadHazardVisionAnalyzer
from computer_vision.preprocessing import (
    preprocess_for_analysis,
    validate_and_sanitize_image,
)
from computer_vision.video_processor import analyze_road_video


def inspect_road_image(
    file_bytes: bytes,
    filename: str,
    include_base64_overlay: bool = True,
) -> Dict[str, Any]:
    """Validate, strip EXIF, preprocess, and run hazard detection/triage on a road image."""
    clean_rgb, sanitized_png_bytes = validate_and_sanitize_image(file_bytes, filename)
    arr_norm = preprocess_for_analysis(clean_rgb)

    analyzer = RoadHazardVisionAnalyzer()
    result = analyzer.analyze(clean_rgb, arr_norm)
    annotated = result.pop("annotated_image")

    if include_base64_overlay:
        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        result["annotated_image_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")

    result["sanitized_size_bytes"] = len(sanitized_png_bytes)
    result["exif_stripped"] = True
    return result


def inspect_road_video(
    file_bytes: bytes,
    filename: str,
    max_frames: int = 6,
) -> Dict[str, Any]:
    """Validate, extract sampled frames, and run hazard detection across road survey video."""
    return analyze_road_video(file_bytes=file_bytes, filename=filename, max_frames=max_frames)
