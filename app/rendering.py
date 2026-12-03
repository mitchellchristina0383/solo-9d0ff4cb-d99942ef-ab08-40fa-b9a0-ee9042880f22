"""Deterministic crop rendering with Pillow.

Renders are pure functions of the source image, crop rectangle and round
snapshot, and the resulting PNG bytes are cached on disk keyed by a content
hash, so repeated/concurrent fetches of the same sample are byte-identical
even across restarts.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
from pathlib import Path

from PIL import Image

from .sampling import project_boxes

CACHE_FORMAT_VERSION = "png-v1"


class CropRenderer:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def cache_path(
        self,
        image_sha256: str,
        crop_x: int,
        crop_y: int,
        crop_width: int,
        crop_height: int,
    ) -> Path:
        # Annotations do not affect pixels; the crop alone determines the PNG.
        key = hashlib.sha256(
            (
                f"{CACHE_FORMAT_VERSION}|{image_sha256}|"
                f"{crop_x},{crop_y},{crop_width},{crop_height}"
            ).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{key}.png"

    def render(
        self,
        source: Path,
        crop_x: int,
        crop_y: int,
        crop_width: int,
        crop_height: int,
    ) -> Path:
        """Render (or reuse) the PNG for one sample; returns the cached path.

        Rendering writes to a unique temp file then atomically renames, so
        concurrent workers never observe a partial file.
        """
        with Image.open(source) as image:
            image.load()
            image_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        path = self.cache_path(image_sha, crop_x, crop_y, crop_width, crop_height)
        if path.exists():
            return path

        with Image.open(source) as image:
            crop = image.convert("RGB").crop(
                (crop_x, crop_y, crop_x + crop_width, crop_y + crop_height)
            )
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG", compress_level=6)
        data = buffer.getvalue()

        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return path


def render_with_overlay(
    source: Path,
    crop_x: int,
    crop_y: int,
    crop_width: int,
    crop_height: int,
    annotations: list[dict],
    image_width: int,
    image_height: int,
) -> bytes:
    """Debug/preview render: crop plus faded boxes, in crop coordinates."""
    from PIL import ImageDraw

    palette = {
        "scratch": (255, 64, 64),
        "stain": (64, 160, 255),
        "pit": (255, 200, 0),
        "crack": (80, 255, 120),
    }
    with Image.open(source) as image:
        crop = image.convert("RGB").crop(
            (crop_x, crop_y, crop_x + crop_width, crop_y + crop_height)
        )
    draw = ImageDraw.Draw(crop)
    projected, _ = project_boxes(
        annotations, crop_x, crop_y, crop_width, crop_height, image_width, image_height
    )
    for box in projected:
        color = palette.get(box["label"], (255, 0, 255))
        draw.rectangle(
            [box["x1"], box["y1"], box["x2"] - 1, box["y2"] - 1],
            outline=color,
            width=2,
        )
        draw.text((box["x1"] + 3, box["y1"] + 2), box["label"], fill=color)
    output = io.BytesIO()
    crop.save(output, format="PNG", compress_level=6)
    return output.getvalue()
