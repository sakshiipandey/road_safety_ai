"""
ROADGUARD AI (Version 1.0) — Road Corridor Segmentation Utilities.
"""

from __future__ import annotations

from typing import List, Sequence


def split_polyline_into_segments(
    coords: Sequence[Sequence[float]],
    max_points_per_segment: int = 5,
) -> List[List[List[float]]]:
    """Split a long road polyline into overlapping sub-segments for localized scoring."""
    pts = [[float(p[0]), float(p[1])] for p in coords]
    if len(pts) <= max_points_per_segment:
        return [pts] if pts else []

    step = max(2, max_points_per_segment - 1)
    chunks: List[List[List[float]]] = []
    for start in range(0, len(pts) - 1, step):
        chunk = pts[start : start + max_points_per_segment]
        if len(chunk) >= 2:
            chunks.append(chunk)
    return chunks
