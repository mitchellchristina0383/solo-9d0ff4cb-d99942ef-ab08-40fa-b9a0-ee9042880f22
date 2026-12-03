"""FastAPI application: deterministic sample re-fetch for plate-defect training."""

from __future__ import annotations

import base64
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from .db import ConflictError, Round, Store
from .models import (
    BatchOut,
    BatchRequest,
    CorrectionOut,
    CorrectionRequest,
    CropOut,
    ErrorBody,
    HealthOut,
    RoundCreate,
    RoundListOut,
    RoundOut,
    SampleOut,
)
from .rendering import CachedCrop, CropCacheError, CropRenderer, render_overlay
from .sampling import crop_origin, project_boxes

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = Path(os.environ.get("PLATE_SAMPLES_DIR", BASE_DIR / "samples"))
DATA_DIR = Path(os.environ.get("PLATE_DATA_DIR", BASE_DIR / "data"))
DB_PATH = Path(os.environ.get("PLATE_DB_PATH", DATA_DIR / "plate.db"))
CACHE_DIR = Path(os.environ.get("PLATE_CACHE_DIR", DATA_DIR / "crops"))
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

store = Store(DB_PATH)
renderer = CropRenderer(CACHE_DIR)


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    store.init()
    if MANIFEST_PATH.exists():
        store.replace_catalogue(load_manifest())
    yield


app = FastAPI(
    title="Plate Defect Sample API",
    version="1.0.0",
    description=(
        "按轮号 + 样本号确定性复取训练样本。开轮时固定随机种子、裁剪尺寸和整套标注；"
        "裁剪原点仅由 (seed, 样本号) 决定，与批次切分、顺序、并发和重启无关。\n\n"
        "在 /docs 演示：先 POST /rounds 开轮，然后 "
        "GET /rounds/{round}/samples/{n} 或 POST /rounds/{round}/batch。\n\n"
        "预览图：/rounds/{round}/samples/{n}/preview。\n\n"
        "取图前会校验磁盘上的裁剪缓存（结构完整、可解码、尺寸与哈希正确）；"
        "坏缓存会在原图仍可读时自动重新裁剪修复。原图也读不到时返回 "
        "503 crop_unavailable 并在 details 里点名样本；批取则整批报错。"
    ),
    lifespan=lifespan,
)


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, details=None):
        self.status = status
        self.code = code
        self.message = message
        self.details = details


@app.exception_handler(APIError)
async def api_error_handler(_: Request, exc: APIError):
    # A temporarily unreadable source may come back; a changed source will not.
    reasons = {
        detail.get("reason")
        for detail in (exc.details or [])
        if isinstance(detail, dict)
    }
    headers = {"Retry-After": "2"} if "source_unreadable" in reasons else None
    return JSONResponse(
        status_code=exc.status,
        content=ErrorBody(
            code=exc.code, message=exc.message, details=exc.details
        ).model_dump(),
        headers=headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    details = [
        {"loc": list(err.get("loc", [])), "msg": err.get("msg", "")}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content=ErrorBody(
            code="validation_error",
            message="request validation failed",
            details=details,
        ).model_dump(),
    )


ROUND_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def get_round_or_404(name: str) -> Round:
    if not ROUND_NAME_RE.match(name):
        raise APIError(404, "round_not_found", f"round {name!r} does not exist")
    round_ = store.get_round(name)
    if round_ is None:
        raise APIError(404, "round_not_found", f"round {name!r} does not exist")
    return round_


def annotation_revision() -> int:
    return store.annotation_revision()


class LocatedSample:
    """Everything needed to answer one (round, sample) fetch, resolved once."""

    __slots__ = (
        "sample",
        "crop_x",
        "crop_y",
        "annotations",
        "projected",
        "dropped",
        "crop",
    )

    def __init__(self, round_: Round, sample_no: int) -> None:
        sample = store.get_sample(sample_no)
        if sample is None:
            raise APIError(404, "sample_not_found", f"sample {sample_no} does not exist")
        width, height = int(sample["width"]), int(sample["height"])
        if round_.crop_width > width or round_.crop_height > height:
            raise APIError(
                422,
                "invalid_crop",
                f"round crop {round_.crop_width}x{round_.crop_height} "
                f"exceeds sample {sample_no} size {width}x{height}",
            )
        crop_x, crop_y = crop_origin(
            round_.seed,
            sample_no,
            width,
            height,
            round_.crop_width,
            round_.crop_height,
        )
        # Always the frozen round snapshot, never the live catalogue, so old
        # rounds keep serving their opening-time annotations long afterwards.
        annotations = store.get_round_annotations(round_.id, sample_no)
        self.sample = sample
        self.crop_x = crop_x
        self.crop_y = crop_y
        self.annotations = annotations
        self.projected, self.dropped = project_boxes(
            annotations,
            crop_x,
            crop_y,
            round_.crop_width,
            round_.crop_height,
            width,
            height,
        )
        try:
            self.crop = renderer.get_crop(
                SAMPLES_DIR / sample["filename"],
                str(sample["sha256"]),
                sample_no,
                crop_x,
                crop_y,
                round_.crop_width,
                round_.crop_height,
            )
        except CropCacheError as exc:
            raise APIError(
                503,
                "crop_unavailable",
                str(exc),
                [
                    {
                        "sample_no": sample_no,
                        "round": round_.name,
                        "reason": exc.reason,
                        "cache_reason": exc.cache_reason,
                        "cache_file": exc.cache_path.name if exc.cache_path else None,
                        "source_file": exc.source_path.name if exc.source_path else None,
                    }
                ],
            ) from exc

    @property
    def sha256(self) -> str:
        """Hash of the bytes actually served; always matches the cached file."""
        return self.crop.sha256


# --------------------------------------------------------------------------
# Ops / catalogue
# --------------------------------------------------------------------------


@app.get("/health", response_model=HealthOut, tags=["ops"])
def health() -> HealthOut:
    return HealthOut(
        status="ok",
        samples=len(store.list_samples()),
        rounds=len(store.list_rounds()),
        annotation_revision=annotation_revision(),
    )


@app.get("/revision", response_model=dict, tags=["corrections"], summary="当前标注修订号")
def revision() -> dict[str, int]:
    return {"annotation_revision": annotation_revision()}


@app.get("/samples", tags=["catalogue"], summary="内置样图目录（当前标注）")
def list_samples() -> dict[str, Any]:
    return {
        "annotation_revision": annotation_revision(),
        "samples": [
            {
                "sample_no": int(s["sample_no"]),
                "file": s["filename"],
                "width": int(s["width"]),
                "height": int(s["height"]),
                "sha256": s["sha256"],
            }
            for s in store.list_samples()
        ],
    }


@app.get("/samples/{sample_no}", tags=["catalogue"], summary="单张样图及其当前标注")
def get_sample(sample_no: int) -> dict[str, Any]:
    sample = store.get_sample(sample_no)
    if sample is None:
        raise APIError(404, "sample_not_found", f"sample {sample_no} does not exist")
    return {
        "sample_no": sample_no,
        "file": sample["filename"],
        "width": int(sample["width"]),
        "height": int(sample["height"]),
        "sha256": sample["sha256"],
        "annotation_revision": annotation_revision(),
        "annotations": store.get_annotations(sample_no),
    }


@app.get("/samples/{sample_no}/image", tags=["catalogue"], summary="原始内置样图")
def get_original_image(sample_no: int) -> FileResponse:
    sample = store.get_sample(sample_no)
    if sample is None:
        raise APIError(404, "sample_not_found", f"sample {sample_no} does not exist")
    return FileResponse(
        SAMPLES_DIR / sample["filename"],
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


# --------------------------------------------------------------------------
# Rounds
# --------------------------------------------------------------------------


@app.post(
    "/rounds",
    response_model=RoundOut,
    status_code=201,
    tags=["rounds"],
    summary="开轮：固定随机种子、裁剪尺寸，并快照整套标注",
)
def create_round(payload: RoundCreate) -> RoundOut:
    samples = store.list_samples()
    if not samples:
        raise APIError(409, "no_samples", "the sample catalogue is empty")
    for row in samples:
        if payload.crop_width > row["width"] or payload.crop_height > row["height"]:
            raise APIError(
                422,
                "invalid_crop",
                f"crop {payload.crop_width}x{payload.crop_height} exceeds sample "
                f"{row['sample_no']} size {row['width']}x{row['height']}",
            )
    try:
        round_ = store.create_round(
            payload.name, str(payload.seed), payload.crop_width, payload.crop_height
        )
    except ConflictError as exc:
        raise APIError(409, "round_exists", str(exc)) from exc
    return _round_out(round_)


def _round_out(round_: Round) -> RoundOut:
    annotations = store.list_round_annotations(round_.id)
    sample_nos = {int(a["sample_no"]) for a in annotations}
    return RoundOut(
        name=round_.name,
        seed=round_.seed,
        crop_width=round_.crop_width,
        crop_height=round_.crop_height,
        created_at=round_.created_at,
        annotation_revision=round_.annotation_rev,
        annotation_count=len(annotations),
        sample_count=len(sample_nos) if sample_nos else len(store.list_samples()),
    )


@app.get("/rounds", response_model=RoundListOut, tags=["rounds"])
def list_rounds() -> RoundListOut:
    return RoundListOut(rounds=[_round_out(r) for r in store.list_rounds()])


@app.get("/rounds/{round_name}", response_model=RoundOut, tags=["rounds"])
def get_round(round_name: str) -> RoundOut:
    return _round_out(get_round_or_404(round_name))


@app.get(
    "/rounds/{round_name}/snapshot",
    tags=["rounds"],
    summary="该轮开轮时冻结的整套标注（按样本分组）",
)
def round_snapshot(round_name: str) -> dict[str, Any]:
    round_ = get_round_or_404(round_name)
    grouped: dict[int, list[dict[str, Any]]] = {}
    for a in store.list_round_annotations(round_.id):
        grouped.setdefault(int(a["sample_no"]), []).append(
            {k: a[k] for k in ("label", "x1", "y1", "x2", "y2")}
        )
    return {
        "round": round_.name,
        "seed": round_.seed,
        "crop_width": round_.crop_width,
        "crop_height": round_.crop_height,
        "created_at": round_.created_at,
        "annotation_revision": round_.annotation_rev,
        "samples": [
            {
                "sample_no": int(s["sample_no"]),
                "annotations": grouped.get(int(s["sample_no"]), []),
            }
            for s in store.list_samples()
        ],
    }


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def build_sample(
    round_: Round, located: LocatedSample, include_base64: bool
) -> tuple[SampleOut, CachedCrop]:
    data = located.crop.data
    sample_no = int(located.sample["sample_no"])
    return SampleOut(
        sample_no=sample_no,
        round=round_.name,
        crop=CropOut(
            x=located.crop_x,
            y=located.crop_y,
            width=round_.crop_width,
            height=round_.crop_height,
        ),
        image_url=f"/rounds/{round_.name}/samples/{sample_no}/image",
        preview_url=f"/rounds/{round_.name}/samples/{sample_no}/preview",
        image_sha256=located.sha256,
        image_base64=(
            base64.b64encode(data).decode("ascii") if include_base64 else None
        ),
        annotations=[dict(b) for b in located.projected],
        dropped_outside=located.dropped,
        annotation_revision=round_.annotation_rev,
    ), located.crop


@app.get(
    "/rounds/{round_name}/samples/{sample_no}",
    response_model=SampleOut,
    tags=["sampling"],
    summary="按轮号+样本号确定性复取一张裁剪图及其框",
)
def get_sample_for_round(
    round_name: str,
    sample_no: int,
    include_image: Annotated[
        bool, Query(description="为 true 时在 JSON 中内嵌 base64 PNG")
    ] = False,
) -> SampleOut:
    round_ = get_round_or_404(round_name)
    sample, _ = build_sample(round_, LocatedSample(round_, sample_no), include_image)
    return sample


@app.post(
    "/rounds/{round_name}/batch",
    response_model=BatchOut,
    tags=["sampling"],
    summary="按样本号批量取图：顺序任意、自动去重、结果按样本号稳定排序",
)
def get_batch(round_name: str, payload: BatchRequest) -> BatchOut:
    round_ = get_round_or_404(round_name)
    unique = sorted(set(payload.sample_nos))
    known = {int(s["sample_no"]) for s in store.list_samples()}
    missing = [n for n in unique if n not in known]
    if missing:
        raise APIError(
            404,
            "sample_not_found",
            "unknown samples",
            [{"sample_no": n} for n in missing],
        )
    # Resolve every sample before building the response: if any one of them
    # has no trustworthy crop the whole batch fails (no partial payload), and
    # all failing samples are named so the caller can diagnose them at once.
    resolved: list[SampleOut] = []
    failures: list[dict[str, Any]] = []
    for n in unique:
        try:
            resolved.append(
                build_sample(round_, LocatedSample(round_, n), payload.include_image)[0]
            )
        except APIError as exc:
            if exc.code != "crop_unavailable":
                raise
            failures.append({"sample_no": n, **(exc.details or [{}])[0]})
    if failures:
        names = ", ".join(str(item["sample_no"]) for item in failures)
        raise APIError(
            503,
            "crop_unavailable",
            f"batch aborted: no trustworthy crop for sample(s) {names}",
            failures,
        )
    return BatchOut(
        round=round_.name,
        seed=round_.seed,
        crop_width=round_.crop_width,
        crop_height=round_.crop_height,
        annotation_revision=round_.annotation_rev,
        samples=resolved,
    )


@app.get(
    "/rounds/{round_name}/samples/{sample_no}/image",
    tags=["sampling"],
    summary="裁剪图 PNG（sha256 与 JSON image_sha256 一致）",
)
def get_sample_image(round_name: str, sample_no: int) -> Response:
    round_ = get_round_or_404(round_name)
    located = LocatedSample(round_, sample_no)
    # Serve the bytes that were verified, not the file on disk: another worker
    # may be repairing that file concurrently.
    return Response(
        content=located.crop.data,
        media_type="image/png",
        headers={
            "Cache-Control": "public, max-age=31536000, immutable",
            "Content-Disposition": (
                f'inline; filename="{round_.name}_sample_{sample_no:04d}.png"'
            ),
            "X-Content-SHA256": located.sha256,
        },
    )


@app.get(
    "/rounds/{round_name}/samples/{sample_no}/preview",
    tags=["sampling"],
    response_class=Response,
    summary="带框预览图，便于在 /docs 中直接查看",
)
def get_sample_preview(round_name: str, sample_no: int) -> Response:
    round_ = get_round_or_404(round_name)
    located = LocatedSample(round_, sample_no)
    # Draw on the exact crop bytes served by /image, so the preview is always
    # the same crop even if the cache is being repaired or the source is gone.
    data = render_overlay(located.crop.data, located.projected)
    return Response(content=data, media_type="image/png")


# --------------------------------------------------------------------------
# Corrections
# --------------------------------------------------------------------------


@app.post(
    "/corrections",
    response_model=CorrectionOut,
    tags=["corrections"],
    summary="成批更正标注：任一框越界则整批退回；已开轮次的快照不变",
)
def correct(payload: CorrectionRequest) -> CorrectionOut:
    try:
        new_rev, results, replayed = store.correct_annotations(
            payload.correction_id,
            payload.expected_rev,
            [u.model_dump() for u in payload.updates],
        )
    except ConflictError as exc:
        message = str(exc)
        if "revision mismatch" in message:
            raise APIError(
                409,
                "revision_mismatch",
                message,
                [{"annotation_revision": annotation_revision()}],
            ) from exc
        if "already used" in message:
            raise APIError(409, "correction_id_reused", message) from exc
        raise APIError(409, "conflict", message) from exc
    except LookupError as exc:
        raise APIError(404, "sample_not_found", str(exc)) from exc
    except ValueError as exc:
        # Rejected inside BEGIN IMMEDIATE; the rollback left nothing changed.
        raise APIError(422, "invalid_annotation", str(exc)) from exc
    return CorrectionOut(
        correction_id=payload.correction_id,
        revision=new_rev,
        results=results,
        replayed=replayed,
    )
