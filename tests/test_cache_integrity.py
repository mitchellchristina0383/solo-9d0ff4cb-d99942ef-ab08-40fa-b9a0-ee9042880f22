"""Cache-integrity regressions: bad cache entries, unreadable sources, concurrency.

These cover the failure the API used to have: a truncated PNG or another
same-size crop dropped into the cache was served as if it were the training
sample, because the cached file path was trusted without checking the bytes.
"""

import hashlib
import importlib
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import rendering  # noqa: E402  (path set up above)
from app.sampling import crop_origin  # noqa: E402


def _reload_app(monkeypatch, tmp_path: Path, samples: Path):
    monkeypatch.setenv("PLATE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PLATE_DB_PATH", str(tmp_path / "data" / "plate.db"))
    monkeypatch.setenv("PLATE_CACHE_DIR", str(tmp_path / "data" / "crops"))
    monkeypatch.setenv("PLATE_SAMPLES_DIR", str(samples))
    import app.main as main_module

    return importlib.reload(main_module)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """App + a private copy of the samples so tests may damage the sources."""
    samples = tmp_path / "samples"
    shutil.copytree(ROOT / "samples", samples)
    main_module = _reload_app(monkeypatch, tmp_path, samples)
    with TestClient(main_module.app) as client:
        yield client, main_module, samples, tmp_path


def make_round(client, name="r1", seed=42, crop=(320, 240)) -> dict:
    response = client.post(
        "/rounds",
        json={"name": name, "seed": seed, "crop_width": crop[0], "crop_height": crop[1]},
    )
    assert response.status_code == 201, response.text
    return response.json()


def entry_paths(main_module, round_name, sample_no) -> tuple[Path, Path]:
    """Cache PNG + sidecar paths for (round, sample); never touches the cache."""
    round_ = main_module.store.get_round(round_name)
    sample = main_module.store.get_sample(sample_no)
    crop_x, crop_y = crop_origin(
        round_.seed,
        sample_no,
        int(sample["width"]),
        int(sample["height"]),
        round_.crop_width,
        round_.crop_height,
    )
    key = main_module.renderer.cache_key(
        str(sample["sha256"]), crop_x, crop_y, round_.crop_width, round_.crop_height
    )
    return main_module.renderer.cache_paths(key)


def build_wrong_same_size_png(width=320, height=240, colour=(7, 8, 9)) -> bytes:
    import io

    image = Image.new("RGB", (width, height), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def write_truncated(png_path: Path, sidecar_path: Path) -> bytes:
    """Chop a verified cache entry's PNG *and* keep its sidecar self-consistent.

    This mimics a buggy/half-finished writer and defeats plain size+hash
    checks; only full PNG structure validation catches it.
    """
    import json

    data = png_path.read_bytes()[:-40]
    png_path.write_bytes(data)
    sidecar = json.loads(sidecar_path.read_text())
    sidecar["size"] = len(data)
    sidecar["output_sha256"] = hashlib.sha256(data).hexdigest()
    sidecar_path.write_text(json.dumps(sidecar))
    return data


# ---------------------------------------------------------------------------
# Bad cache entries are repaired when the source is unchanged
# ---------------------------------------------------------------------------


def test_truncated_cache_entry_is_repaired(env):
    client, main_module, _, _ = env
    make_round(client)
    before = client.get("/rounds/r1/samples/1").json()
    png_path, sidecar_path = entry_paths(main_module, "r1", 1)

    truncated = write_truncated(png_path, sidecar_path)
    assert not rendering.png_is_complete(truncated)

    repaired = client.get("/rounds/r1/samples/1").json()
    assert repaired["image_sha256"] == before["image_sha256"]
    image = client.get(repaired["image_url"])
    assert image.status_code == 200
    assert hashlib.sha256(image.content).hexdigest() == before["image_sha256"]
    # The repaired file is complete on disk, so a restart would trust it.
    assert rendering.png_is_complete(png_path.read_bytes())


def test_same_size_wrong_image_is_repaired(env):
    client, main_module, _, _ = env
    make_round(client)
    # Populate first, so the entry (and its sidecar) exists before damage.
    expected = client.get("/rounds/r1/samples/2").json()["image_sha256"]
    png_path, _ = entry_paths(main_module, "r1", 2)

    # Another crop of the exact same size was dropped in this entry's slot.
    png_path.write_bytes(build_wrong_same_size_png())
    wrong_hash = hashlib.sha256(png_path.read_bytes()).hexdigest()
    assert wrong_hash != expected

    repaired = client.get("/rounds/r1/samples/2").json()
    assert repaired["image_sha256"] == expected
    assert hashlib.sha256(client.get(repaired["image_url"]).content).hexdigest() == expected


def test_missing_sidecar_forces_reverification(env):
    client, main_module, _, _ = env
    make_round(client)
    expected = client.get("/rounds/r1/samples/3").json()["image_sha256"]
    png_path, sidecar_path = entry_paths(main_module, "r1", 3)

    png_path.write_bytes(build_wrong_same_size_png())
    sidecar_path.unlink()
    body = client.get("/rounds/r1/samples/3").json()
    assert body["image_sha256"] == expected


def test_changed_source_version_is_not_silently_recropped(env):
    client, main_module, samples, _ = env
    make_round(client)
    expected = client.get("/rounds/r1/samples/4").json()["image_sha256"]
    png_path, sidecar_path = entry_paths(main_module, "r1", 4)
    png_path.write_bytes(b"not a png")
    sidecar_path.unlink()

    # The original image was replaced with different content: the round's
    # expected pixels can no longer be reproduced, so fail loudly.
    source = samples / main_module.store.get_sample(4)["filename"]
    replacement = build_wrong_same_size_png(960, 640)
    source.write_bytes(replacement)

    response = client.get("/rounds/r1/samples/4")
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "crop_unavailable"
    assert body["details"][0]["sample_no"] == 4
    assert body["details"][0]["reason"] == "source_version_changed"
    assert expected != hashlib.sha256(replacement).hexdigest()


# ---------------------------------------------------------------------------
# Verified cache keeps working while the source is temporarily unavailable
# ---------------------------------------------------------------------------


def test_verified_crop_survives_source_loss_and_restart(tmp_path, monkeypatch):
    samples = tmp_path / "samples"
    shutil.copytree(ROOT / "samples", samples)
    main_module = _reload_app(monkeypatch, tmp_path, samples)
    with TestClient(main_module.app) as first:
        make_round(first, name="persist")
        before = first.get("/rounds/persist/samples/5").json()
        image_before = first.get(before["image_url"]).content
        preview_before = first.get(before["preview_url"]).content

    # Source disappears while keeping the verified cache: simulate a restart
    # with a fresh app import (process state gone) but same data dir.
    for file in samples.glob("*.png"):
        file.unlink()
    main_module = _reload_app(monkeypatch, tmp_path, samples)
    with TestClient(main_module.app) as second:
        after = second.get("/rounds/persist/samples/5").json()
        assert after["image_sha256"] == before["image_sha256"]
        image_after = second.get(after["image_url"])
        assert image_after.status_code == 200
        assert image_after.content == image_before
        preview_after = second.get(after["preview_url"])
        assert preview_after.status_code == 200
        assert preview_after.content == preview_before


# ---------------------------------------------------------------------------
# Errors identify the sample; batches fail as a whole
# ---------------------------------------------------------------------------


def test_bad_cache_without_source_errors_with_sample(env):
    client, main_module, samples, _ = env
    make_round(client)
    client.get("/rounds/r1/samples/6")  # populate and verify the entry
    png_path, sidecar_path = entry_paths(main_module, "r1", 6)
    png_path.write_bytes(b"truncated")
    sidecar_path.unlink()
    source = samples / main_module.store.get_sample(6)["filename"]
    source.unlink()

    response = client.get("/rounds/r1/samples/6")
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "crop_unavailable"
    detail = body["details"][0]
    assert detail["sample_no"] == 6
    assert detail["round"] == "r1"
    assert detail["reason"] == "source_unreadable"
    assert detail["source_file"] == source.name


def test_missing_cache_and_missing_source_errors_with_sample(env):
    client, main_module, samples, _ = env
    make_round(client)
    png_path, sidecar_path = entry_paths(main_module, "r1", 7)
    png_path.unlink(missing_ok=True)
    sidecar_path.unlink(missing_ok=True)
    (samples / main_module.store.get_sample(7)["filename"]).unlink()

    body = client.get("/rounds/r1/samples/7").json()
    assert body["code"] == "crop_unavailable"
    assert body["details"][0]["sample_no"] == 7
    assert body["details"][0]["reason"] == "source_unreadable"
    assert body["details"][0]["cache_reason"] == "sidecar_missing"


def test_batch_fails_as_a_whole_when_one_sample_is_unavailable(env):
    client, main_module, samples, _ = env
    make_round(client)
    client.get("/rounds/r1/samples/8")  # populate and verify the entry
    png_path, sidecar_path = entry_paths(main_module, "r1", 8)
    png_path.write_bytes(build_wrong_same_size_png())
    sidecar_path.write_text('{"bogus": true}')
    (samples / main_module.store.get_sample(8)["filename"]).unlink()

    # Neighbours are perfectly healthy, but no partial batch is returned.
    response = client.post(
        "/rounds/r1/batch",
        json={"sample_nos": [1, 8, 9], "include_image": True},
    )
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "crop_unavailable"
    assert body["details"][0]["sample_no"] == 8
    assert "samples" not in body
    # Healthy entries still work and keep their hashes.
    healthy = client.get("/rounds/r1/samples/1").json()
    assert hashlib.sha256(client.get(healthy["image_url"]).content).hexdigest() == (
        healthy["image_sha256"]
    )


def test_single_and_batch_hashes_match_downloads_and_previews(env):
    client, main_module, _, _ = env
    make_round(client)
    for sample_no in range(1, 13):
        single = client.get(f"/rounds/r1/samples/{sample_no}").json()
        download = client.get(single["image_url"])
        assert download.status_code == 200
        digest = hashlib.sha256(download.content).hexdigest()
        assert digest == single["image_sha256"]
        assert download.headers["X-Content-SHA256"] == digest
        # base64 payload is the very same PNG
        with_b64 = client.get(
            f"/rounds/r1/samples/{sample_no}", params={"include_image": "true"}
        ).json()
        import base64

        assert base64.b64decode(with_b64["image_base64"]) == download.content
        # preview draws on those same pixels
        preview = client.get(single["preview_url"])
        assert preview.status_code == 200
        assert preview.content == rendering.render_overlay(
            download.content, single["annotations"]
        )

    batch = client.post(
        "/rounds/r1/batch", json={"sample_nos": list(range(12, 0, -1)), "include_image": True}
    ).json()
    assert [s["sample_no"] for s in batch["samples"]] == list(range(1, 13))
    for sample in batch["samples"]:
        download = client.get(sample["image_url"])
        assert sample["image_sha256"] == hashlib.sha256(download.content).hexdigest()


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


def test_concurrent_repair_returns_only_complete_correct_images(env):
    client, main_module, _, _ = env
    make_round(client)
    expected = client.get("/rounds/r1/samples/9").json()["image_sha256"]
    client.get("/rounds/r1/samples/9")  # entry must exist before we damage it
    png_path, sidecar_path = entry_paths(main_module, "r1", 9)
    png_path.write_bytes(build_wrong_same_size_png())
    sidecar_path.unlink()

    barrier = threading.Barrier(16)

    def fetch(_: int) -> str:
        barrier.wait()
        body = client.get("/rounds/r1/samples/9").json()
        image = client.get(body["image_url"])
        digest = hashlib.sha256(image.content).hexdigest()
        # Every response must be a complete PNG of the right size...
        assert rendering.png_is_complete(image.content)
        with Image.open(__import__("io").BytesIO(image.content)) as im:
            assert im.size == (320, 240)
            assert im.mode == "RGB"
        # ...and the expected crop, never the wrong bytes that were planted.
        assert body["image_sha256"] == digest == expected
        return digest

    with ThreadPoolExecutor(max_workers=16) as pool:
        digests = list(pool.map(fetch, range(16)))
    assert set(digests) == {expected}
    assert rendering.png_is_complete(png_path.read_bytes())
    assert hashlib.sha256(png_path.read_bytes()).hexdigest() == expected


def test_repair_of_one_entry_does_not_block_other_healthy_entries(env):
    client, main_module, _, _ = env
    make_round(client)
    client.get("/rounds/r1/samples/1")  # make sure the entry exists on disk
    healthy = client.get("/rounds/r1/samples/2").json()
    png_path, sidecar_path = entry_paths(main_module, "r1", 1)
    png_path.write_bytes(build_wrong_same_size_png())
    sidecar_path.unlink()

    round_ = main_module.store.get_round("r1")
    located1 = main_module.LocatedSample(round_, 1)
    key = main_module.renderer.cache_key(
        str(located1.sample["sha256"]),
        located1.crop_x,
        located1.crop_y,
        round_.crop_width,
        round_.crop_height,
    )
    holding = threading.Event()
    release = threading.Event()

    def hold_repair_lock() -> None:
        with main_module.renderer._key_lock(key):
            holding.set()
            release.wait(10)

    thread = threading.Thread(target=hold_repair_lock, daemon=True)
    thread.start()
    assert holding.wait(5)

    # While sample 1's repair lock is held, sample 2 is served normally.
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.get, healthy["image_url"])
        image = future.result(timeout=5)
    assert image.status_code == 200
    assert hashlib.sha256(image.content).hexdigest() == healthy["image_sha256"]

    release.set()
    thread.join(5)  # the held repair then completes correctly
    repaired = client.get("/rounds/r1/samples/1").json()
    assert hashlib.sha256(client.get(repaired["image_url"]).content).hexdigest() == (
        repaired["image_sha256"]
    )
