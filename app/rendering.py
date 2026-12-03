"""Deterministic, *verified* crop rendering with Pillow.

Renders are pure functions of the source image and crop rectangle.  The PNG
bytes are cached on disk under a key derived from the sample's recorded
(source) SHA-256 plus the crop rectangle, and every cache entry carries a
sidecar describing the exact bytes it must contain.  A cache hit is only
served after the file is re-hashed, structurally parsed and fully decoded:

* a truncated PNG,
* a valid PNG of the same size but other pixels (``同尺寸错图``), and
* a cache entry whose sidecar is missing or unparsable

are all treated as a miss.  If the source image is readable *and still
matches its recorded SHA-256* the crop is rendered again and the entry is
replaced atomically.  If the source is temporarily unreadable the verified
cache entry keeps being served, including across process restarts, because
verification never needs the source.  If neither is possible the caller gets
a :class:`CropCacheError` identifying the sample.

Repair of one entry is serialised per cache key (thread lock + ``flock``), so
concurrent re-fetches of the same crop cannot observe a half-written file,
while unrelated cache entries are served without taking any lock at all.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import logging
import os
import tempfile
import threading
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

CACHE_FORMAT_VERSION = "png-v2"
SIDECAR_VERSION = 1
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXPECTED_MODE = "RGB"

logger = logging.getLogger(__name__)


class CropCacheError(Exception):
    """A crop could neither be verified from cache nor rebuilt from source."""

    def __init__(
        self,
        reason: str,
        message: str,
        sample_no: int,
        cache_path: Path | None = None,
        source_path: Path | None = None,
        cache_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.cache_reason = cache_reason
        self.sample_no = sample_no
        self.cache_path = cache_path
        self.source_path = source_path


@dataclass(frozen=True)
class CachedCrop:
    """Verified crop bytes. ``path`` is None if the cache write failed."""

    path: Path | None
    data: bytes
    sha256: str
    crop_width: int
    crop_height: int


def png_is_complete(data: bytes) -> bool:
    """True only if ``data`` is a complete, CRC-valid PNG ending in IEND.

    ``PIL.Image.load()`` happily decodes a PNG whose trailing IEND chunk was
    chopped off, so file length alone cannot rule out truncation.  Parsing
    every chunk and its CRC does.
    """
    if len(data) < len(PNG_SIGNATURE) or not data.startswith(PNG_SIGNATURE):
        return False
    offset = len(PNG_SIGNATURE)
    saw_ihdr = False
    total = len(data)
    while offset < total:
        if offset + 8 > total:
            return False
        length = int.from_bytes(data[offset : offset + 4], "big")
        chunk_type = data[offset + 4 : offset + 8]
        body_start = offset + 8
        body_end = body_start + length
        if body_end + 4 > total:
            return False
        crc = int.from_bytes(data[body_end : body_end + 4], "big")
        expected_crc = zlib.crc32(data[offset + 4 : body_end]) & 0xFFFFFFFF
        if crc != expected_crc:
            return False
        if chunk_type == b"IHDR":
            saw_ihdr = True
        if chunk_type == b"IEND":
            return saw_ihdr and length == 0 and body_end + 4 == total
        offset = body_end + 4
    return False


def _decodes_as(data: bytes, width: int, height: int) -> bool:
    """Decode all pixels and confirm the exact expected size and mode."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return image.size == (width, height) and image.mode == EXPECTED_MODE
    except Exception:  # UnidentifiedImageError, OSError, ValueError, ...
        return False


def _write_atomic(path: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


class CropRenderer:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock_dir = self.cache_dir / "locks"
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self._guard = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}

    # -- cache naming -------------------------------------------------------

    def cache_key(
        self,
        source_sha256: str,
        crop_x: int,
        crop_y: int,
        crop_width: int,
        crop_height: int,
    ) -> str:
        # Annotations do not affect pixels; the source version + crop alone
        # determine the PNG.  The *recorded* source hash is used (rather than
        # re-hashing the file) so a verified entry can be located even while
        # the source image is temporarily unavailable.
        return hashlib.sha256(
            (
                f"{CACHE_FORMAT_VERSION}|{source_sha256}|"
                f"{crop_x},{crop_y},{crop_width},{crop_height}"
            ).encode("utf-8")
        ).hexdigest()

    def cache_paths(self, key: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{key}.png", self.cache_dir / f"{key}.json"

    def cache_path(
        self,
        image_sha256: str,
        crop_x: int,
        crop_y: int,
        crop_width: int,
        crop_height: int,
    ) -> Path:
        """Path of the PNG cache entry for a crop (kept for API compatibility)."""
        key = self.cache_key(image_sha256, crop_x, crop_y, crop_width, crop_height)
        return self.cache_paths(key)[0]

    # -- locking ------------------------------------------------------------

    @contextmanager
    def _key_lock(self, key: str):
        with self._guard:
            lock = self._thread_locks.setdefault(key, threading.Lock())
        with lock:
            # flock serialises repairs across processes (uvicorn workers /
            # container restarts sharing the mounted cache volume).
            try:
                fd = os.open(self.lock_dir / f"{key}.lock", os.O_CREAT | os.O_RDWR, 0o600)
            except PermissionError:
                # A read-only cache volume still allows serving verified
                # entries and re-rendering in memory; it just cannot repair
                # the file.  The sidecar write will fail the same way and be
                # reported without turning into a wrong-image response.
                fd = None
            try:
                if fd is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                if fd is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    os.close(fd)

    # -- verification -------------------------------------------------------

    def _read_verified(
        self,
        png_path: Path,
        sidecar_path: Path,
        source_sha256: str,
        crop_x: int,
        crop_y: int,
        crop_width: int,
        crop_height: int,
    ) -> tuple[bytes | None, str]:
        """Return ``(data, "")`` for a trustworthy entry, else ``(None, reason)``."""
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None, "sidecar_missing"
        except (OSError, ValueError):
            return None, "sidecar_unreadable"
        if not isinstance(sidecar, dict):
            return None, "sidecar_unreadable"
        if sidecar.get("sidecar_version") != SIDECAR_VERSION:
            return None, "sidecar_version"
        if sidecar.get("format") != CACHE_FORMAT_VERSION:
            return None, "cache_format"
        if sidecar.get("source_sha256") != source_sha256:
            return None, "source_sha256_mismatch"
        if sidecar.get("crop") != {
            "x": crop_x,
            "y": crop_y,
            "width": crop_width,
            "height": crop_height,
        }:
            return None, "crop_mismatch"
        if sidecar.get("width") != crop_width or sidecar.get("height") != crop_height:
            return None, "dimensions_mismatch"
        output_sha = sidecar.get("output_sha256")
        expected_size = sidecar.get("size")
        if not isinstance(output_sha, str) or not isinstance(expected_size, int):
            return None, "sidecar_unreadable"

        try:
            data = png_path.read_bytes()
        except FileNotFoundError:
            return None, "cache_missing"
        except OSError:
            return None, "cache_unreadable"
        if len(data) != expected_size:
            return None, "size_mismatch"
        if hashlib.sha256(data).hexdigest() != output_sha:
            return None, "content_sha256_mismatch"
        if not png_is_complete(data):
            return None, "cache_incomplete"
        if not _decodes_as(data, crop_width, crop_height):
            return None, "cache_undecodable"
        return data, ""

    # -- source rendering ---------------------------------------------------

    def _render_from_source(
        self,
        source: Path,
        source_sha256: str,
        sample_no: int,
        crop_x: int,
        crop_y: int,
        crop_width: int,
        crop_height: int,
        cache_path: Path,
        cache_reason: str,
    ) -> bytes:
        try:
            raw = source.read_bytes()
        except OSError as exc:
            raise CropCacheError(
                "source_unreadable",
                f"sample {sample_no}: the cached crop is unusable "
                f"({cache_reason}) and the source image {source.name} cannot be "
                f"read ({exc.strerror or exc})",
                sample_no,
                cache_path=cache_path,
                source_path=source,
                cache_reason=cache_reason,
            ) from exc

        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != source_sha256:
            raise CropCacheError(
                "source_version_changed",
                f"sample {sample_no}: the cached crop is unusable "
                f"({cache_reason}) and the source image {source.name} no longer "
                f"matches the recorded version (catalogue {source_sha256[:12]}…, "
                f"on disk {actual_sha[:12]}…)",
                sample_no,
                cache_path=cache_path,
                source_path=source,
                cache_reason=cache_reason,
            )

        try:
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                if crop_x + crop_width > image.width or crop_y + crop_height > image.height:
                    raise ValueError("crop exceeds source image")
                crop = image.convert(EXPECTED_MODE).crop(
                    (crop_x, crop_y, crop_x + crop_width, crop_y + crop_height)
                )
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise CropCacheError(
                "source_unreadable",
                f"sample {sample_no}: the cached crop is unusable "
                f"({cache_reason}) and the source image {source.name} cannot be "
                f"decoded ({exc})",
                sample_no,
                cache_path=cache_path,
                source_path=source,
                cache_reason=cache_reason,
            ) from exc

        buffer = io.BytesIO()
        crop.save(buffer, format="PNG", compress_level=6)
        data = buffer.getvalue()

        # Never publish bytes we could not verify ourselves.
        if not png_is_complete(data) or not _decodes_as(data, crop_width, crop_height):
            raise CropCacheError(
                "render_failed",
                f"sample {sample_no}: re-rendered crop failed verification",
                sample_no,
                cache_path=cache_path,
                source_path=source,
                cache_reason=cache_reason,
            )
        return data

    def _store(
        self,
        cache_path: Path,
        sidecar_path: Path,
        data: bytes,
        source_sha256: str,
        crop_x: int,
        crop_y: int,
        crop_width: int,
        crop_height: int,
    ) -> None:
        sidecar = {
            "sidecar_version": SIDECAR_VERSION,
            "format": CACHE_FORMAT_VERSION,
            "source_sha256": source_sha256,
            "crop": {
                "x": crop_x,
                "y": crop_y,
                "width": crop_width,
                "height": crop_height,
            },
            "width": crop_width,
            "height": crop_height,
            "mode": EXPECTED_MODE,
            "output_sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        _write_atomic(cache_path, data)
        # Sidecar second: until it is in place a reader sees a mismatch and
        # waits for the lock instead of trusting the new bytes.
        _write_atomic(
            sidecar_path,
            json.dumps(sidecar, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        )

    # -- public API ---------------------------------------------------------

    def get_crop(
        self,
        source: str | Path,
        source_sha256: str,
        sample_no: int,
        crop_x: int,
        crop_y: int,
        crop_width: int,
        crop_height: int,
    ) -> CachedCrop:
        """Return verified crop bytes, repairing a bad/missing cache if possible.

        Verified entries are served without touching the source image, so they
        survive the source being temporarily unreadable (and across restarts).
        """
        source = Path(source)
        key = self.cache_key(source_sha256, crop_x, crop_y, crop_width, crop_height)
        cache_path, sidecar_path = self.cache_paths(key)
        args = (
            cache_path,
            sidecar_path,
            source_sha256,
            crop_x,
            crop_y,
            crop_width,
            crop_height,
        )

        data, reason = self._read_verified(*args)
        if data is not None:
            return CachedCrop(
                cache_path, data, hashlib.sha256(data).hexdigest(), crop_width, crop_height
            )

        with self._key_lock(key):
            # Someone else may have repaired (or won) while we waited.
            data, reason = self._read_verified(*args)
            if data is not None:
                return CachedCrop(
                    cache_path, data, hashlib.sha256(data).hexdigest(), crop_width, crop_height
                )

            data = self._render_from_source(
                source,
                source_sha256,
                sample_no,
                crop_x,
                crop_y,
                crop_width,
                crop_height,
                cache_path,
                reason,
            )
            try:
                self._store(
                    cache_path,
                    sidecar_path,
                    data,
                    source_sha256,
                    crop_x,
                    crop_y,
                    crop_width,
                    crop_height,
                )
            except OSError:
                # The bytes are correct; failing to persist them must not
                # turn a readable source into an error response.
                logger.exception("could not persist verified crop cache %s", cache_path)
                return CachedCrop(
                    None, data, hashlib.sha256(data).hexdigest(), crop_width, crop_height
                )

        if reason:
            logger.info("repaired crop cache %s (%s)", key, reason)
        return CachedCrop(
            cache_path, data, hashlib.sha256(data).hexdigest(), crop_width, crop_height
        )


_PALETTE = {
    "scratch": (255, 64, 64),
    "stain": (64, 160, 255),
    "pit": (255, 200, 0),
    "crack": (80, 255, 120),
}


def render_overlay(crop_png: bytes, projected: list[dict]) -> bytes:
    """Draw boxes on the *same verified crop bytes* served as the image.

    Taking the crop PNG instead of re-opening/re-cropping the source
    guarantees the preview and the sample image are the same pixels even when
    the source is unavailable or has been replaced on disk.
    """
    with Image.open(io.BytesIO(crop_png)) as image:
        image.load()
        crop = image.convert(EXPECTED_MODE)
    draw = ImageDraw.Draw(crop)
    for box in projected:
        color = _PALETTE.get(box["label"], (255, 0, 255))
        draw.rectangle(
            [box["x1"], box["y1"], box["x2"] - 1, box["y2"] - 1],
            outline=color,
            width=2,
        )
        draw.text((box["x1"] + 3, box["y1"] + 2), box["label"], fill=color)
    output = io.BytesIO()
    crop.save(output, format="PNG", compress_level=6)
    return output.getvalue()
