"""Live cache-integrity self-check against a real uvicorn process.

Starts the API on a temporary data dir with its own copy of ``samples/``, then
deliberately damages the crop cache and the source images to prove:

* a truncated or same-size-wrong cache PNG is never served, and is repaired
  when the source is still readable;
* verified entries keep serving after the source images disappear and the
  process restarts;
* an unrepairable entry fails with a 503 naming the sample, and a batch with
  one bad sample fails as a whole (no partial payload);
* concurrent re-fetches during repair only ever return complete, correct PNGs;
* single/batch reported SHA-256 always matches the downloaded PNG.

Usage:
    python scripts/cache_selfcheck.py            # uses this interpreter
    python scripts/cache_selfcheck.py --python /path/to/python

The interpreter must have the project's requirements installed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


class Api:
    def __init__(self, base: str) -> None:
        self.base = base

    def request(self, method: str, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, exc.read()

    def json(self, path: str, body: dict | None = None) -> dict:
        method = "GET" if body is None else "POST"
        _, _, raw = self.request(method, path, body)
        return json.loads(raw)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(python: str, work: Path, port: int) -> subprocess.Popen:
    env = {
        **os.environ,
        "PLATE_SAMPLES_DIR": str(work / "samples"),
        "PLATE_DATA_DIR": str(work / "data"),
        "PLATE_DB_PATH": str(work / "data" / "plate.db"),
        "PLATE_CACHE_DIR": str(work / "data" / "crops"),
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT), os.environ.get("PYTHONPATH", "")])
        ),
    }
    process = subprocess.Popen(
        [python, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    api = Api(f"http://127.0.0.1:{port}")
    deadline = time.time() + 30
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit("server exited early")
        try:
            status, _, _ = api.request("GET", "/health")
            if status == 200:
                return process
        except urllib.error.URLError:
            pass
        time.sleep(0.1)
    process.kill()
    raise SystemExit("server did not become healthy")


def stop_server(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def find_cache_entry(work: Path, sample: dict) -> tuple[Path, Path]:
    """Locate the cache PNG + sidecar for a sample from its sidecar metadata."""
    crop = sample["crop"]
    for sidecar_path in (work / "data" / "crops").glob("*.json"):
        sidecar = json.loads(sidecar_path.read_text())
        if (
            sidecar.get("crop")
            == {
                "x": crop["x"],
                "y": crop["y"],
                "width": crop["width"],
                "height": crop["height"],
            }
            and sidecar.get("output_sha256") == sample["image_sha256"]
        ):
            return sidecar_path.with_suffix(".png"), sidecar_path
    raise SystemExit(f"cache entry for sample {sample['sample_no']} not found")


def truncate_entry(png: Path, sidecar: Path | None) -> None:
    data = png.read_bytes()
    png.write_bytes(data[: len(data) // 2])
    if sidecar is not None:
        sidecar.unlink()


def same_size_wrong_png(width: int, height: int) -> bytes:
    # A tiny valid PNG of the right size, encoded by hand would be verbose;
    # leverage Pillow via the app's own dependency set.
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (7, 8, 9)).save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    python = args.python

    work = Path(tempfile.mkdtemp(prefix="plate-cachecheck-"))
    shutil.copytree(SAMPLES, work / "samples")
    port = free_port()
    failures: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        print(("PASS " if condition else "FAIL ") + name + (f" — {detail}" if not condition else ""))
        if not condition:
            failures.append(name)

    process = start_server(python, work, port)
    api = Api(f"http://127.0.0.1:{port}")
    try:
        status, _, body = api.request(
            "POST",
            "/rounds",
            {"name": "cachecheck", "seed": 20241203, "crop_width": 320, "crop_height": 240},
        )
        check("open round", status == 201, body.decode())
        _, _, first = api.request("GET", "/rounds/cachecheck/samples/1")
        sample1 = json.loads(first)
        status, _, image = api.request("GET", sample1["image_url"])
        check(
            "warm sample 1 and hash matches download",
            status == 200 and hashlib.sha256(image).hexdigest() == sample1["image_sha256"],
        )

        # --- truncated cache entry, source readable -> repair -----------------
        sample3 = api.json("/rounds/cachecheck/samples/3")
        png3, sidecar3 = find_cache_entry(work, sample3)
        truncate_entry(png3, sidecar3)
        status, _, body = api.request("GET", "/rounds/cachecheck/samples/3")
        repaired3 = json.loads(body)
        check(
            "truncated cache repaired from source",
            status == 200 and repaired3["image_sha256"] == sample3["image_sha256"],
            body[:200].decode(errors="replace"),
        )
        status, _, image = api.request("GET", repaired3["image_url"])
        check("repaired image bytes complete", status == 200 and image.startswith(b"\x89PNG"))

        # --- same-size wrong image, sidecar removed -> repair -----------------
        sample4 = api.json("/rounds/cachecheck/samples/4")
        png4, sidecar4 = find_cache_entry(work, sample4)
        png4.write_bytes(same_size_wrong_png(320, 240))
        sidecar4.unlink()
        status, _, body = api.request("GET", "/rounds/cachecheck/samples/4")
        repaired4 = json.loads(body)
        check(
            "same-size wrong image repaired",
            status == 200 and repaired4["image_sha256"] == sample4["image_sha256"],
        )

        # --- bad cache + unreadable source ------------------------------------
        sample6 = api.json("/rounds/cachecheck/samples/6")
        png6, sidecar6 = find_cache_entry(work, sample6)
        truncate_entry(png6, sidecar6)
        source6 = work / "samples" / sample6["file"] if "file" in sample6 else None
        if source6 is None:
            catalogue = api.json("/samples/6")
            source6 = work / "samples" / catalogue["file"]
        source6.unlink()

        def fetch6(_: int) -> tuple[int, dict]:
            status, _, body = api.request("GET", "/rounds/cachecheck/samples/6")
            return status, json.loads(body) if body else {}

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(fetch6, range(32)))
        check(
            "32 concurrent fetches of unrepairable sample all fail 503",
            all(status == 503 and body.get("details", [{}])[0].get("sample_no") == 6
                for status, body in results),
            str(results[:2]),
        )
        check(
            "error names the sample and reason",
            results[0][1]["code"] == "crop_unavailable"
            and results[0][1]["details"][0]["source_file"] == source6.name
            and results[0][1]["details"][0]["reason"] == "source_unreadable",
            json.dumps(results[0][1]),
        )

        # healthy neighbours still answer while sample 6 is broken
        healthy = api.json("/rounds/cachecheck/samples/2")
        status, _, image = api.request("GET", healthy["image_url"])
        check(
            "healthy entries still served during failure",
            status == 200 and hashlib.sha256(image).hexdigest() == healthy["image_sha256"],
        )

        # batch containing one bad sample fails as a whole
        status, _, body = api.request(
            "POST",
            "/rounds/cachecheck/batch",
            {"sample_nos": [1, 2, 6], "include_image": True},
        )
        batch_error = json.loads(body)
        check(
            "batch aborts as a whole",
            status == 503 and batch_error["code"] == "crop_unavailable"
            and "samples" not in batch_error
            and batch_error["details"][0]["sample_no"] == 6,
            body[:300].decode(errors="replace"),
        )

        # --- concurrent repair of a corrupt entry ----------------------------
        sample9 = api.json("/rounds/cachecheck/samples/9")
        png9, sidecar9 = find_cache_entry(work, sample9)
        png9.write_bytes(same_size_wrong_png(320, 240))
        sidecar9.unlink()

        def fetch9(_: int) -> str:
            status, _, body = api.request("GET", "/rounds/cachecheck/samples/9")
            assert status == 200, body
            sample = json.loads(body)
            _, _, image = api.request("GET", sample["image_url"])
            digest = hashlib.sha256(image).hexdigest()
            assert digest == sample["image_sha256"] == sample9["image_sha256"]
            assert image.startswith(b"\x89PNG")
            return digest

        with ThreadPoolExecutor(max_workers=16) as pool:
            digests = list(pool.map(fetch9, range(32)))
        check(
            "32 concurrent fetches during repair all correct",
            set(digests) == {sample9["image_sha256"]},
            str(set(digests)),
        )

        # --- source restored, sample 6 repaired -------------------------------
        shutil.copy(SAMPLES / source6.name, source6)
        status, _, body = api.request("GET", "/rounds/cachecheck/samples/6")
        restored = json.loads(body)
        check(
            "sample 6 repaired once source returns",
            status == 200 and restored["image_sha256"] == sample6["image_sha256"],
        )

        # --- batch hash equality across all samples --------------------------
        nos = [s["sample_no"] for s in api.json("/samples")["samples"]]
        batch = api.json(
            "/rounds/cachecheck/batch", {"sample_nos": nos, "include_image": True}
        )
        all_match = True
        for sample in batch["samples"]:
            _, _, image = api.request("GET", sample["image_url"])
            all_match &= hashlib.sha256(image).hexdigest() == sample["image_sha256"]
            _, _, preview = api.request("GET", sample["preview_url"])
            all_match &= preview.startswith(b"\x89PNG")
        check("all batch hashes match downloads", all_match)
        # Warm sample 5 before the source is removed.
        warmed = json.loads(api.request("GET", "/rounds/cachecheck/samples/5")[2])
        # A second round with a different crop is opened but never fetched:
        # after the restart it has neither cache nor source.
        status, _, body = api.request(
            "POST",
            "/rounds",
            {"name": "cold", "seed": 7, "crop_width": 400, "crop_height": 300},
        )
        check("open never-fetched round", status == 201, body.decode())
    finally:
        stop_server(process)

    # --- restart with the source images removed, cache intact ----------------

    for source in (work / "samples").glob("*.png"):
        source.unlink()
    process = start_server(python, work, port)
    api = Api(f"http://127.0.0.1:{port}")
    try:
        status, _, body = api.request("GET", "/rounds/cachecheck/samples/5")
        after = json.loads(body)
        check(
            "verified crop survives restart with source gone",
            status == 200 and after["image_sha256"] == warmed["image_sha256"],
            body[:300].decode(errors="replace"),
        )
        status, _, image = api.request("GET", after["image_url"])
        check("restart image bytes match", status == 200
              and hashlib.sha256(image).hexdigest() == warmed["image_sha256"])
        status, _, preview = api.request("GET", after["preview_url"])
        check("preview still renders from verified crop", status == 200 and preview.startswith(b"\x89PNG"))

        # Never-warmed sample now has no source and no cache -> named error.
        status, _, body = api.request("GET", "/rounds/cold/samples/1")
        missing = json.loads(body)
        check(
            "never-warmed sample with no source errors naming sample",
            status == 503 and missing["details"][0]["sample_no"] == 1
            and missing["details"][0]["reason"] == "source_unreadable",
            body[:300].decode(errors="replace"),
        )
        # The warmed cache from the other round still serves the same pixels.
        status, _, body = api.request("GET", "/rounds/cachecheck/samples/5")
        check(
            "warmed round unaffected in cold-source run",
            status == 200 and json.loads(body)["image_sha256"] == warmed["image_sha256"],
        )
        status, _, body = api.request("GET", "/docs")
        check("/docs served", status == 200)
    finally:
        stop_server(process)
        shutil.rmtree(work, ignore_errors=True)

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all live cache checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
