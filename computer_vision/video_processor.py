"""
ROADGUARD AI 2.0 — Road Video Upload Validation & Frame Extraction Pipeline.
"""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from config import settings
from computer_vision.detector import RoadHazardVisionAnalyzer
from computer_vision.preprocessing import ImageValidationError, preprocess_for_analysis


class VideoValidationError(ValueError):
    """Raised when an uploaded video fails size, extension, or decoding checks."""


def validate_video_upload(file_bytes: bytes, filename: str) -> None:
    if not file_bytes:
        raise VideoValidationError("Uploaded video file is empty.")
    if len(file_bytes) > settings.MAX_VIDEO_SIZE_BYTES:
        max_mb = settings.MAX_VIDEO_SIZE_BYTES / (1024 * 1024)
        raise VideoValidationError(f"Video exceeds maximum allowed size of {max_mb:.1f} MB.")
    ext = Path(filename or "").suffix.lower()
    if ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
        raise VideoValidationError(
            f"Unsupported video extension '{ext}'. Allowed: {', '.join(settings.ALLOWED_VIDEO_EXTENSIONS)}"
        )


def extract_video_frames(
    file_bytes: bytes,
    filename: str,
    max_frames: int = 8,
) -> Dict[str, Any]:
    """
    Extract evenly spaced RGB frames from an uploaded road survey video.
    Uses `cv2.VideoCapture` when OpenCV is installed, or `torchvision.io.read_video` fallback.
    """
    validate_video_upload(file_bytes, filename)
    ext = Path(filename or "video.mp4").suffix.lower() or ".mp4"

    with tempfile.NamedTemporaryFile(suffix=ext, delete=True) as tmp:
        tmp.write(file_bytes)
        tmp.flush()

        # 1. Try OpenCV VideoCapture
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(tmp.name)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if total_frames <= 0:
                raise RuntimeError("No readable video frames via OpenCV.")
            indices = np.linspace(0, max(0, total_frames - 1), min(max_frames, total_frames), dtype=int)
            frames: List[Dict[str, Any]] = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(
                    {
                        "frame_index": int(idx),
                        "timestamp_sec": round(float(idx) / max(fps, 1.0), 2),
                        "image": Image.fromarray(rgb),
                    }
                )
            cap.release()
            return {
                "decoder": "opencv_videocapture",
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "frames": frames,
            }
        except ImportError:
            pass

        # 2. Fallback to torchvision.io.read_video
        try:
            from torchvision.io import read_video  # type: ignore

            vid_tensor, _, info = read_video(tmp.name, pts_unit="sec")
            total_frames = int(vid_tensor.shape[0])
            fps = float(info.get("video_fps", 25.0) or 25.0)
            if total_frames <= 0:
                raise RuntimeError("Video stream contained 0 frames.")
            indices = np.linspace(0, max(0, total_frames - 1), min(max_frames, total_frames), dtype=int)
            frames = []
            for idx in indices:
                arr = vid_tensor[int(idx)].numpy().astype(np.uint8)
                frames.append(
                    {
                        "frame_index": int(idx),
                        "timestamp_sec": round(float(idx) / max(fps, 1.0), 2),
                        "image": Image.fromarray(arr),
                    }
                )
            return {
                "decoder": "torchvision_io",
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "frames": frames,
            }
        except Exception as exc:
            raise VideoValidationError(
                f"Unable to decode video stream in current environment (install opencv-python-headless or PyAV): {exc}"
            ) from exc


def analyze_road_video(
    file_bytes: bytes,
    filename: str,
    max_frames: int = 6,
) -> Dict[str, Any]:
    """Extract sampled frames from road video and run hazard detection on each frame."""
    extracted = extract_video_frames(file_bytes, filename, max_frames=max_frames)
    analyzer = RoadHazardVisionAnalyzer()

    frame_results: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {}
    worst_severity = "Low"
    sev_rank = {"Low": 1, "Medium": 2, "High": 3}

    for item in extracted["frames"]:
        img: Image.Image = item["image"].convert("RGB")
        arr_norm = preprocess_for_analysis(img)
        res = analyzer.analyze(img, arr_norm)
        annotated = res.pop("annotated_image")

        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        for cls in res["detected_classes"]:
            class_counts[cls] = class_counts.get(cls, 0) + 1
        if sev_rank.get(res["overall_severity"], 1) > sev_rank.get(worst_severity, 1):
            worst_severity = res["overall_severity"]

        frame_results.append(
            {
                "frame_index": item["frame_index"],
                "timestamp_sec": item["timestamp_sec"],
                "top_suggested_class": res["top_suggested_class"],
                "overall_severity": res["overall_severity"],
                "detections": res.get("detections", []),
                "annotated_image_base64": b64_img,
            }
        )

    return {
        "filename": Path(filename).name,
        "decoder": extracted["decoder"],
        "total_video_frames": extracted["total_frames"],
        "fps": extracted["fps"],
        "sampled_frames_count": len(frame_results),
        "analysis_mode": analyzer.get_pipeline_capabilities()["active_backend"],
        "is_ai_model": analyzer.has_yolo_pt,
        "overall_severity": worst_severity,
        "detection_summary": class_counts,
        "frames": frame_results,
        "requires_human_confirmation": True,
    }
