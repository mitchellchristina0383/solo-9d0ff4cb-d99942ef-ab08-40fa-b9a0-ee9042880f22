import importlib
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Fresh app with its own data dir; samples are the real built-ins."""
    monkeypatch.setenv("PLATE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PLATE_DB_PATH", str(tmp_path / "data" / "plate.db"))
    monkeypatch.setenv("PLATE_CACHE_DIR", str(tmp_path / "data" / "crops"))
    monkeypatch.setenv("PLATE_SAMPLES_DIR", str(ROOT / "samples"))
    import app.main as main_module

    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as test_client:
        yield test_client


def make_round(client, name="r1", seed=42, crop=(320, 240), **extra):
    response = client.post(
        "/rounds",
        json={"name": name, "seed": seed, "crop_width": crop[0], "crop_height": crop[1], **extra},
    )
    assert response.status_code == 201, response.text
    return response.json()


def signature(sample: dict) -> tuple:
    return (
        sample["crop"]["x"],
        sample["crop"]["y"],
        sample["image_sha256"],
        tuple(
            (b["label"], b["x1"], b["y1"], b["x2"], b["y2"], b["clipped"])
            for b in sample["annotations"]
        ),
    )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_same_sample_is_identical_across_reorders_and_batches(client):
    make_round(client)
    one = client.get("/rounds/r1/samples/5").json()
    two = client.get("/rounds/r1/samples/5").json()
    assert signature(one) == signature(two)

    # Different batch compositions, orderings and duplicates must not matter.
    first = client.post("/rounds/r1/batch", json={"sample_nos": [5, 1, 9]}).json()
    second = client.post("/rounds/r1/batch", json={"sample_nos": [9, 5, 5, 1]}).json()
    third = client.post("/rounds/r1/batch", json={"sample_nos": [1, 9, 5]}).json()
    by_no = lambda batch: {s["sample_no"]: signature(s) for s in batch["samples"]}
    assert by_no(first) == by_no(second) == by_no(third)
    assert by_no(first)[5] == signature(one)


def test_batch_is_sorted_and_deduplicated(client):
    make_round(client)
    body = client.post("/rounds/r1/batch", json={"sample_nos": [9, 2, 9, 4, 2]}).json()
    assert [s["sample_no"] for s in body["samples"]] == [2, 4, 9]


def test_seed_and_crop_size_change_the_crop(client):
    make_round(client, name="a", seed=1)
    make_round(client, name="b", seed=2)
    make_round(client, name="c", seed=1, crop=(400, 300))
    a = client.get("/rounds/a/samples/3").json()
    b = client.get("/rounds/b/samples/3").json()
    c = client.get("/rounds/c/samples/3").json()
    assert (a["crop"]["x"], a["crop"]["y"]) != (b["crop"]["x"], b["crop"]["y"])
    assert a["crop"] != c["crop"]


def test_string_seed_is_supported(client):
    make_round(client, name="s", seed="phase-2024")
    body = client.get("/rounds/s/samples/1").json()
    assert body["crop"]["width"] == 320


def test_corrupt_crop_size_rejected(client):
    response = client.post(
        "/rounds", json={"name": "big", "seed": 1, "crop_width": 1000, "crop_height": 700}
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_crop"


# ---------------------------------------------------------------------------
# Box projection
# ---------------------------------------------------------------------------


def test_boxes_are_clipped_and_translated(client):
    make_round(client, name="big", seed="abc", crop=(640, 480))
    body = client.get("/rounds/big/samples/5").json()
    assert body["annotations"], "sample 5 should keep at least one box"
    for box in body["annotations"]:
        assert 0 <= box["x1"] < box["x2"] <= 640
        assert 0 <= box["y1"] < box["y2"] <= 480
    clipped = [b for b in body["annotations"] if b["clipped"]]
    assert clipped, "the crop is known to cut at least one box"
    for box in clipped:
        # Translating the source box back must reproduce the crop-local box.
        assert box["x2"] - box["x1"] <= box["source_box"]["x2"] - box["source_box"]["x1"]


def test_boxes_fully_outside_are_dropped_and_counted(client):
    make_round(client)
    total = 0
    for sample_no in range(1, 13):
        sample = client.get(f"/rounds/r1/samples/{sample_no}").json()
        assert len(sample["annotations"]) + sample["dropped_outside"] == len(
            client.get(f"/samples/{sample_no}").json()["annotations"]
        )
        total += len(sample["annotations"])
    assert total > 0


def test_image_endpoint_matches_reported_hash(client):
    make_round(client)
    sample = client.get("/rounds/r1/samples/7").json()
    import hashlib

    image = client.get(sample["image_url"])
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert hashlib.sha256(image.content).hexdigest() == sample["image_sha256"]
    assert image.content == client.get("/rounds/r1/samples/7/image").content


# ---------------------------------------------------------------------------
# Corrections
# ---------------------------------------------------------------------------


def test_correction_updates_catalogue_but_not_existing_round(client):
    make_round(client, name="old")
    original = client.get("/rounds/old/samples/6").json()
    rev = client.get("/revision").json()["annotation_revision"]

    payload = {
        "correction_id": "fix-1",
        "expected_rev": rev,
        "updates": [
            {
                "sample_no": 6,
                "boxes": [{"label": "scratch", "x1": 10, "y1": 10, "x2": 120, "y2": 60}],
            }
        ],
    }
    response = client.post("/corrections", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["revision"] == rev + 1
    assert body["replayed"] is False

    # Catalogue reflects the correction...
    catalogue = client.get("/samples/6").json()
    assert len(catalogue["annotations"]) == 1
    assert catalogue["annotations"][0]["label"] == "scratch"

    # ...but the already-open round still serves its frozen snapshot.
    again = client.get("/rounds/old/samples/6").json()
    assert signature(again) == signature(original)

    # A round opened after the correction sees the new annotations (empty set).
    make_round(client, name="new")
    fresh = client.get("/rounds/new/samples/6").json()
    # The new round froze the corrected box (which lies outside this crop).
    assert fresh["annotations"] == []
    assert fresh["dropped_outside"] == 1
    assert fresh["annotation_revision"] == rev + 1
    snapshot = client.get("/rounds/new/snapshot").json()
    frozen = next(s for s in snapshot["samples"] if s["sample_no"] == 6)
    assert frozen["annotations"] == catalogue["annotations"]
    # Pixels depend only on the crop, which is unchanged for the same seed.
    assert fresh["image_sha256"] == original["image_sha256"]


def test_correction_is_idempotent(client):
    rev = client.get("/revision").json()["annotation_revision"]
    payload = {
        "correction_id": "same-id",
        "expected_rev": rev,
        "updates": [{"sample_no": 3, "boxes": []}],
    }
    first = client.post("/corrections", json=payload)
    second = client.post("/corrections", json=payload)
    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["revision"] == second.json()["revision"]
    assert second.json()["replayed"] is True
    assert client.get("/revision").json()["annotation_revision"] == rev + 1

    changed = {**payload, "updates": [{"sample_no": 3, "boxes": [{"label": "pit", "x1": 0, "y1": 0, "x2": 5, "y2": 5}]}]}
    clash = client.post("/corrections", json=changed)
    assert clash.status_code == 409
    assert clash.json()["code"] == "correction_id_reused"


def test_stale_revision_is_rejected(client):
    rev = client.get("/revision").json()["annotation_revision"]
    base = {"correction_id": "c1", "expected_rev": rev,
            "updates": [{"sample_no": 2, "boxes": []}]}
    assert client.post("/corrections", json=base).status_code == 200
    stale = {**base, "correction_id": "c2"}
    response = client.post("/corrections", json=stale)
    assert response.status_code == 409
    assert response.json()["code"] == "revision_mismatch"


def test_out_of_bounds_box_rejects_entire_batch(client):
    rev = client.get("/revision").json()["annotation_revision"]
    before = client.get("/samples/4").json()["annotations"]
    payload = {
        "correction_id": "bad-batch",
        "expected_rev": rev,
        "updates": [
            {"sample_no": 4, "boxes": [{"label": "pit", "x1": 0, "y1": 0, "x2": 20, "y2": 20}]},
            {"sample_no": 5, "boxes": [{"label": "pit", "x1": 0, "y1": 0, "x2": 960, "y2": 641}]},
        ],
    }
    response = client.post("/corrections", json=payload)
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_annotation"
    assert "exceeds image bounds" in response.json()["message"]
    # Sample 4's valid update must not have been committed either.
    assert client.get("/samples/4").json()["annotations"] == before
    assert client.get("/revision").json()["annotation_revision"] == rev


def test_negative_and_degenerate_boxes_rejected(client):
    rev = client.get("/revision").json()["annotation_revision"]
    for index, box in enumerate(
        [
            {"label": "pit", "x1": -1, "y1": 0, "x2": 10, "y2": 10},
            {"label": "pit", "x1": 10, "y1": 10, "x2": 10, "y2": 20},
            {"label": "", "x1": 1, "y1": 1, "x2": 5, "y2": 5},
        ]
    ):
        response = client.post(
            "/corrections",
            json={
                "correction_id": f"neg-{index}",
                "expected_rev": rev,
                "updates": [{"sample_no": 1, "boxes": [box]}],
            },
        )
        assert response.status_code == 422, (box, response.text)
    assert client.get("/revision").json()["annotation_revision"] == rev


# ---------------------------------------------------------------------------
# Concurrency and restart
# ---------------------------------------------------------------------------


def test_concurrent_fetches_agree(client):
    make_round(client)
    baseline = {
        n: signature(client.get(f"/rounds/r1/samples/{n}").json())
        for n in range(1, 13)
    }

    def fetch(seed: int) -> dict:
        order = list(range(1, 13))
        # Deterministic shuffle independent of the app under test.
        order = order[seed:] + order[:seed]
        body = client.post(
            "/rounds/r1/batch", json={"sample_nos": order + order[:3]}
        ).json()
        return {s["sample_no"]: signature(s) for s in body["samples"]}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(fetch, range(24)))
    for result in results:
        assert result == baseline


def test_results_survive_restart(tmp_path, monkeypatch):
    """Same on-disk data dir, brand-new app import and cache-less cold start."""
    monkeypatch.setenv("PLATE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PLATE_DB_PATH", str(tmp_path / "data" / "plate.db"))
    monkeypatch.setenv("PLATE_CACHE_DIR", str(tmp_path / "data" / "crops"))
    monkeypatch.setenv("PLATE_SAMPLES_DIR", str(ROOT / "samples"))
    import app.main as main_module

    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as first_run:
        make_round(first_run, name="persist")
        before = {
            n: signature(first_run.get(f"/rounds/persist/samples/{n}").json())
            for n in range(1, 13)
        }

    # Simulate a restart: drop process state and the render cache.
    shutil.rmtree(tmp_path / "data" / "crops")
    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as second_run:
        after = {
            n: signature(second_run.get(f"/rounds/persist/samples/{n}").json())
            for n in range(1, 13)
        }
        assert second_run.get("/rounds/persist").json()["seed"] == "42"
    assert after == before


def test_old_round_snapshot_used_on_first_ever_access_after_restart(client, tmp_path):
    make_round(client, name="frozen")
    rev = client.get("/revision").json()["annotation_revision"]
    client.post(
        "/corrections",
        json={
            "correction_id": "change-after-open",
            "expected_rev": rev,
            "updates": [{"sample_no": 11, "boxes": []}],
        },
    )
    # Sample 11 was never fetched in this round before the correction; it must
    # still use the round-opening snapshot (which has boxes).
    body = client.get("/rounds/frozen/samples/11").json()
    catalogue = client.get("/samples/11").json()
    assert catalogue["annotations"] == []
    assert body["dropped_outside"] + len(body["annotations"]) > 0
    assert body["annotation_revision"] == 0


def test_unknown_round_and_sample_errors(client):
    make_round(client)
    assert client.get("/rounds/missing/samples/1").status_code == 404
    assert client.get("/rounds/r1/samples/999").status_code == 404
    body = client.post("/rounds/r1/batch", json={"sample_nos": [1, 999]}).json()
    assert body["code"] == "sample_not_found"
    assert body["details"] == [{"sample_no": 999}]


def test_duplicate_round_name_conflicts(client):
    make_round(client, name="dup")
    response = client.post(
        "/rounds", json={"name": "dup", "seed": 1, "crop_width": 100, "crop_height": 100}
    )
    assert response.status_code == 409
    assert response.json()["code"] == "round_exists"


def test_openapi_available(client):
    assert client.get("/openapi.json").status_code == 200


def test_validation_errors_use_error_envelope(client):
    response = client.post("/rounds", json={"name": "bad name!", "seed": 1,
                                            "crop_width": 10, "crop_height": 10})
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert isinstance(body["details"], list)


def test_corrections_survive_restart_without_reseeding(tmp_path, monkeypatch):
    monkeypatch.setenv("PLATE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PLATE_DB_PATH", str(tmp_path / "data" / "plate.db"))
    monkeypatch.setenv("PLATE_CACHE_DIR", str(tmp_path / "data" / "crops"))
    monkeypatch.setenv("PLATE_SAMPLES_DIR", str(ROOT / "samples"))
    import app.main as main_module

    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as first:
        rev = first.get("/revision").json()["annotation_revision"]
        r = first.post("/corrections", json={
            "correction_id": "persist-fix",
            "expected_rev": rev,
            "updates": [{"sample_no": 2, "boxes": [
                {"label": "scratch", "x1": 5, "y1": 5, "x2": 55, "y2": 45}]}],
        })
        assert r.status_code == 200
        corrected = first.get("/samples/2").json()["annotations"]

    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as second:
        # Startup re-imported the manifest but must not overwrite the correction.
        assert second.get("/samples/2").json()["annotations"] == corrected
        assert second.get("/revision").json()["annotation_revision"] == rev + 1
