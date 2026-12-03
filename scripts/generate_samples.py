"""Generate the built-in, deterministic plate/board sample images and manifest.

The images are synthetic, but contain realistic-looking defects (scratches,
stains, pits and cracks) with pixel boxes.  Running this script twice produces
byte-identical images and manifests.

Usage:
    python scripts/generate_samples.py [--out samples]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageOps

WIDTH = 960
HEIGHT = 640
SAMPLE_COUNT = 12
GENERATOR_VERSION = 1


def _background(rng: random.Random) -> Image.Image:
    """A low-frequency, slightly rolled metal/board-looking background."""
    tint = rng.choice(
        [
            (138, 145, 150),
            (162, 156, 143),
            (128, 138, 134),
            (172, 166, 152),
        ]
    )

    # Smooth, low-frequency blotches around a mid-grey, tinted base.
    low = Image.effect_noise((WIDTH // 12, HEIGHT // 12), 46).convert("L")
    low = low.resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
    bands = [
        low.point(lambda v, c=c: max(0, min(255, c + (v - 128) * 0.42)))
        for c in tint
    ]
    image = Image.merge("RGB", bands)

    # Fine sensor-like grain.
    fine = Image.effect_noise((WIDTH, HEIGHT), 12).convert("L")
    grain = fine.point(lambda v: 128 + (v - 128) // 4).convert("RGB")
    image = ImageChops.add(image, grain, scale=1.0, offset=-128)

    draw = ImageDraw.Draw(image)
    # Faint roller / machining marks.
    for _ in range(rng.randint(3, 7)):
        y = rng.randint(10, HEIGHT - 10)
        shade = rng.randint(-12, 12)
        color = tuple(max(0, min(255, c + shade)) for c in tint)
        draw.line([(0, y), (WIDTH, y + rng.randint(-3, 3))], fill=color, width=1)
    return image


def _box_from_points(points, pad: int) -> tuple[int, int, int, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (
        max(0, int(min(xs)) - pad),
        max(0, int(min(ys)) - pad),
        min(WIDTH, int(max(xs)) + pad),
        min(HEIGHT, int(max(ys)) + pad),
    )


def _draw_scratch(draw: ImageDraw.ImageDraw, rng: random.Random):
    margin = 50
    x = rng.randint(margin, WIDTH - margin)
    y = rng.randint(margin, HEIGHT - margin)
    angle = rng.uniform(-0.55, 0.55)
    length = rng.randint(90, 240)
    points = [(x, y)]
    steps = rng.randint(2, 4)
    for i in range(1, steps + 1):
        t = i / steps
        px = x + math.cos(angle) * length * t + rng.randint(-7, 7)
        py = y + math.sin(angle) * length * t + rng.randint(-7, 7)
        points.append((px, py))
    width = rng.randint(2, 4)
    draw.line(points, fill=(38, 33, 28), width=width, joint="curve")
    draw.line(
        [(px + 1, py + 1) for px, py in points],
        fill=(148, 142, 128),
        width=1,
        joint="curve",
    )
    return "scratch", _box_from_points(points, 7)


def _draw_stain(draw: ImageDraw.ImageDraw, rng: random.Random):
    radius_x = rng.randint(24, 60)
    radius_y = rng.randint(18, 52)
    cx = rng.randint(radius_x + 12, WIDTH - radius_x - 12)
    cy = rng.randint(radius_y + 12, HEIGHT - radius_y - 12)
    bbox = (cx - radius_x, cy - radius_y, cx + radius_x, cy + radius_y)
    draw.ellipse(bbox, fill=(63, 48, 37))
    draw.ellipse(
        (bbox[0] + 6, bbox[1] + 5, bbox[2] - 7, bbox[3] - 6),
        fill=(86, 64, 46),
    )
    draw.ellipse(
        (bbox[0] + 13, bbox[1] + 11, bbox[2] - 15, bbox[3] - 14),
        outline=(118, 92, 66),
        width=2,
    )
    return "stain", (bbox[0] - 3, bbox[1] - 3, bbox[2] + 3, bbox[3] + 3)


def _draw_pit(draw: ImageDraw.ImageDraw, rng: random.Random):
    radius = rng.randint(6, 15)
    cx = rng.randint(radius + 10, WIDTH - radius - 10)
    cy = rng.randint(radius + 10, HEIGHT - radius - 10)
    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
    draw.ellipse(bbox, fill=(30, 28, 26))
    draw.ellipse(
        (cx - radius + 2, cy - radius + 2, cx + radius - 3, cy + radius - 3),
        outline=(126, 122, 112),
        width=2,
    )
    draw.arc(
        (cx - radius + 3, cy - radius + 3, cx + radius - 3, cy + radius - 3),
        200,
        330,
        fill=(156, 152, 142),
        width=1,
    )
    return "pit", (bbox[0] - 4, bbox[1] - 4, bbox[2] + 4, bbox[3] + 4)


def _draw_crack(draw: ImageDraw.ImageDraw, rng: random.Random):
    x = rng.randint(60, WIDTH - 160)
    y = rng.randint(60, HEIGHT - 60)
    length = rng.randint(120, 260)
    direction = rng.choice([-1, 1])
    points = [(x, y)]
    cursor_x, cursor_y = x, y
    while cursor_x < x + length and 0 < cursor_y < HEIGHT:
        cursor_x += rng.randint(16, 34)
        cursor_y += direction * rng.randint(8, 30)
        points.append((cursor_x, cursor_y))
    draw.line(points, fill=(46, 40, 32), width=rng.randint(2, 3), joint="curve")
    draw.line(
        [(px, py + 1) for px, py in points],
        fill=(138, 132, 118),
        width=1,
        joint="curve",
    )
    return "crack", _box_from_points(points, 6)


DRAWERS = [_draw_scratch, _draw_stain, _draw_pit, _draw_crack]


def generate_sample(sample_no: int) -> tuple[Image.Image, list[dict]]:
    rng = random.Random(10_000 + sample_no)
    image = _background(rng)
    draw = ImageDraw.Draw(image)

    count = 1 + (sample_no % 3)  # 1..3 defects per sample
    annotations = []
    for index in range(count):
        drawer = DRAWERS[(sample_no + index * 2) % len(DRAWERS)]
        label, (x1, y1, x2, y2) = drawer(draw, rng)
        # Keep an odd half-open style but make sure the box has area.
        x1, y1 = max(0, min(WIDTH - 1, x1)), max(0, min(HEIGHT - 1, y1))
        x2, y2 = max(x1 + 1, min(WIDTH, x2)), max(y1 + 1, min(HEIGHT, y2))
        annotations.append(
            {"label": label, "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)}
        )
    annotations.sort(key=lambda a: (a["y1"], a["x1"], a["label"]))
    return image, annotations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "samples"))
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    for sample_no in range(1, SAMPLE_COUNT + 1):
        image, annotations = generate_sample(sample_no)
        filename = f"sample_{sample_no:04d}.png"
        path = out_dir / filename
        image.save(path, format="PNG", compress_level=9, optimize=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        samples.append(
            {
                "sample_no": sample_no,
                "file": filename,
                "width": WIDTH,
                "height": HEIGHT,
                "sha256": digest,
                "annotations": annotations,
            }
        )

    manifest = {
        "generator_version": GENERATOR_VERSION,
        "width": WIDTH,
        "height": HEIGHT,
        "samples": samples,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(samples)} samples to {out_dir}")


if __name__ == "__main__":
    main()
