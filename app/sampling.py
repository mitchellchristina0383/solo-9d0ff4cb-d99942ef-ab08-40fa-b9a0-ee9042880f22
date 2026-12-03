"""Deterministic crop selection and annotation projection.

The crop origin for a sample is derived purely from ``(seed, sample_no)`` and the
image size, so batch order, batching boundaries, worker count and process
restarts cannot influence the result.  No Python RNG state is involved.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable


def crop_origin(
    seed: str | int,
    sample_no: int,
    image_width: int,
    image_height: int,
    crop_width: int,
    crop_height: int,
) -> tuple[int, int]:
    """Return the top-left corner of the deterministic crop.

    Both axes get independent 64-bit values from one SHA-256 digest.
    """
    max_x = image_width - crop_width
    max_y = image_height - crop_height
    if max_x < 0 or max_y < 0:
        raise ValueError("crop is larger than the image")
    material = f"plate-crop-v1:{seed}:{sample_no}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    x = int.from_bytes(digest[0:8], "big") % (max_x + 1)
    y = int.from_bytes(digest[8:16], "big") % (max_y + 1)
    return x, y


def clamp_box(
    box: dict[str, Any], image_width: int, image_height: int
) -> dict[str, Any] | None:
    """Defensively clamp a stored box to the image. Returns None if empty."""
    x1 = max(0, min(int(box["x1"]), image_width))
    y1 = max(0, min(int(box["y1"]), image_height))
    x2 = max(0, min(int(box["x2"]), image_width))
    y2 = max(0, min(int(box["y2"]), image_height))
    if x2 <= x1 or y2 <= y1:
        return None
    return {**box, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def project_boxes(
    annotations: Iterable[dict[str, Any]],
    crop_x: int,
    crop_y: int,
    crop_width: int,
    crop_height: int,
    image_width: int,
    image_height: int,
) -> tuple[list[dict[str, Any]], int]:
    """Clip annotations to the crop and translate to crop-local coordinates.

    Boxes fully outside the crop are dropped.  Partially visible boxes are
    clipped; their original coordinates are retained in ``source_box`` so the
    trainer can see what was clipped.  Result order is stable and independent
    of input order.  ``dropped`` counts boxes absent from the result for any
    reason (fully outside, or a degenerate stored box).
    """
    crop_x2 = crop_x + crop_width
    crop_y2 = crop_y + crop_height
    projected: list[dict[str, Any]] = []
    dropped = 0

    for annotation in annotations:
        box = clamp_box(annotation, image_width, image_height)
        if box is None:
            dropped += 1
            continue
        ix1 = max(box["x1"], crop_x)
        iy1 = max(box["y1"], crop_y)
        ix2 = min(box["x2"], crop_x2)
        iy2 = min(box["y2"], crop_y2)
        if ix2 <= ix1 or iy2 <= iy1:
            dropped += 1
            continue
        projected.append(
            {
                "label": box["label"],
                "x1": ix1 - crop_x,
                "y1": iy1 - crop_y,
                "x2": ix2 - crop_x,
                "y2": iy2 - crop_y,
                "clipped": (ix1, iy1, ix2, iy2)
                != (box["x1"], box["y1"], box["x2"], box["y2"]),
                "source_box": {
                    "x1": box["x1"],
                    "y1": box["y1"],
                    "x2": box["x2"],
                    "y2": box["y2"],
                },
            }
        )

    projected.sort(key=lambda b: (b["y1"], b["x1"], b["x2"], b["y2"], b["label"]))
    return projected, dropped
