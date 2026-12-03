"""Live self-check against a running API: determinism, concurrency, corrections.

Usage: python scripts/selfcheck.py http://127.0.0.1:8000
"""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import httpx


def sig(sample: dict) -> str:
    boxes = [(b["label"], b["x1"], b["y1"], b["x2"], b["y2"], b["clipped"]) for b in sample["annotations"]]
    return json.dumps(
        [sample["crop"]["x"], sample["crop"]["y"], sample["image_sha256"], boxes],
        separators=(",", ":"),
    )


def main(base: str) -> int:
    failures: list[str] = []
    with httpx.Client(base_url=base, timeout=30.0) as client:
        def check(name: str, cond: bool, detail: str = "") -> None:
            print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail and not cond else ""))
            if not cond:
                failures.append(name)

        health = client.get("/health").json()
        check("health", health["status"] == "ok", str(health))

        name = "selfcheck"
        r = client.post("/rounds", json={"name": name, "seed": 20241203, "crop_width": 320, "crop_height": 240})
        if r.status_code == 409:
            name = "selfcheck2"
            r = client.post("/rounds", json={"name": name, "seed": 20241203, "crop_width": 320, "crop_height": 240})
        check("open round", r.status_code == 201, r.text)
        n_samples = len(client.get("/samples").json()["samples"])
        nos = list(range(1, n_samples + 1))

        baseline = {n: sig(client.get(f"/rounds/{name}/samples/{n}").json()) for n in nos}
        queries = [client.get(f"/rounds/{name}/samples/{n}").json()["image_url"] for n in nos[:5]]
        hashes = {}
        for url in queries:
            body = client.get(url).content
            hashes[url] = hashlib.sha256(body).hexdigest()
        check(
            "image endpoint hash matches JSON",
            all(
                hashes[f"/rounds/{name}/samples/{n}/image"] == json.loads(baseline[n])[2]
                for n in nos[:5]
            ),
        )

        for _ in range(3):
            batch = client.post(f"/rounds/{name}/batch", json={"sample_nos": nos}).json()
            check("full batch matches baseline", {s["sample_no"]: sig(s) for s in batch["samples"]} == baseline)

        rev_order = client.post(f"/rounds/{name}/batch", json={"sample_nos": nos[::-1] + [3, 3]}).json()
        check("reversed/duplicated batch matches baseline", {s["sample_no"]: sig(s) for s in rev_order["samples"]} == baseline)

        def fetch(chunk: int):
            order = nos[chunk:] + nos[:chunk]
            body = client.post(f"/rounds/{name}/batch", json={"sample_nos": order}).json()
            return {s["sample_no"]: sig(s) for s in body["samples"]}

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(fetch, range(32)))
        check("32 concurrent reordered batches match baseline", all(r == baseline for r in results))

        # Corrections: split one box into two, then batch-fetch again.
        rev = client.get("/revision").json()["annotation_revision"]
        source = client.get("/samples/5").json()
        original_boxes = source["annotations"]
        edit = []
        for b in original_boxes:
            if b["x2"] - b["x1"] > 20 and b["y2"] - b["y1"] > 20:
                mx = (b["x1"] + b["x2"]) // 2
                edit.append({**b, "x2": mx})
                edit.append({**b, "x1": mx})
            else:
                edit.append(b)
        correction = {
            "correction_id": "selfcheck-fix-1",
            "expected_rev": rev,
            "updates": [{"sample_no": 5, "boxes": edit}],
        }
        r = client.post("/corrections", json=correction)
        check("batch correction accepted", r.status_code == 200, r.text)
        new_rev = r.json().get("revision")

        # A stale correction is refused and leaves the data untouched.
        stale = {**correction, "correction_id": "selfcheck-stale"}
        r = client.post("/corrections", json=stale)
        check("stale revision refused", r.status_code == 409 and r.json()["code"] == "revision_mismatch", r.text)

        # An out-of-bounds box rolls back the entire batch.
        r = client.post(
            "/corrections",
            json={
                "correction_id": "selfcheck-bad",
                "expected_rev": new_rev,
                "updates": [
                    {"sample_no": 6, "boxes": []},
                    {"sample_no": 7, "boxes": [{"label": "pit", "x1": 0, "y1": 0, "x2": 999, "y2": 10}]},
                ],
            },
        )
        check("out-of-bounds rejects whole batch", r.status_code == 422, r.text)
        check("revision unchanged after rejected batch", client.get("/revision").json()["annotation_revision"] == new_rev)
        check("sample 6 untouched after rejected batch", client.get("/samples/6").json()["annotations"] != [])

        # The open round keeps its frozen annotations.
        after = sig(client.get(f"/rounds/{name}/samples/5").json())
        check("open round keeps frozen annotations", after == baseline[5])

        # A fresh round sees the corrected annotations.
        fresh_name = name + "-new"
        r = client.post("/rounds", json={"name": fresh_name, "seed": 20241203, "crop_width": 320, "crop_height": 240})
        check("new round opens after correction", r.status_code in (201, 409), r.text)
        if r.status_code == 201:
            fresh = client.get(f"/rounds/{fresh_name}/samples/5").json()
            snapshot = client.get(f"/rounds/{fresh_name}/snapshot").json()
            frozen5 = next(s for s in snapshot["samples"] if s["sample_no"] == 5)
            check("new round froze corrected annotations", frozen5["annotations"] == edit, json.dumps(frozen5["annotations"]))
            check("new round projection consistent", all(0 <= b["x1"] < b["x2"] <= 320 for b in fresh["annotations"]))

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all live checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
