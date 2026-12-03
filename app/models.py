"""Pydantic request/response models."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictInt, field_validator

MAX_BATCH = 64


class BoxIn(BaseModel):
    label: Annotated[str, Field(min_length=1, max_length=64)]
    x1: StrictInt
    y1: StrictInt
    x2: StrictInt
    y2: StrictInt

    @field_validator("label")
    @classmethod
    def _strip_label(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("label must not be blank")
        return value


class SampleUpdate(BaseModel):
    sample_no: Annotated[int, Field(ge=1)]
    boxes: list[BoxIn] = Field(default_factory=list, max_length=200)


class CorrectionRequest(BaseModel):
    correction_id: Annotated[str, Field(min_length=1, max_length=128)]
    expected_rev: Annotated[int, Field(ge=0)]
    updates: Annotated[list[SampleUpdate], Field(min_length=1, max_length=MAX_BATCH)]


class BatchRequest(BaseModel):
    sample_nos: Annotated[list[int], Field(min_length=1, max_length=256)]
    include_image: bool = False


class RoundCreate(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")]
    seed: Annotated[
        StrictInt | str,
        Field(description="Training seed; integers and strings are accepted"),
    ]
    crop_width: Annotated[int, Field(ge=16, le=4096)]
    crop_height: Annotated[int, Field(ge=16, le=4096)]

    @field_validator("seed")
    @classmethod
    def _seed_not_blank(cls, value: int | str) -> int | str:
        if isinstance(value, bool):
            raise ValueError("seed must be an integer or string, not a boolean")
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("seed must not be blank")
            if len(value) > 128:
                raise ValueError("seed is too long")
        return value


class BoxOut(BaseModel):
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    clipped: bool
    source_box: dict[str, int]


class CropOut(BaseModel):
    x: int
    y: int
    width: int
    height: int


class SampleOut(BaseModel):
    sample_no: int
    round: str
    crop: CropOut
    image_url: str
    preview_url: str
    image_sha256: str
    image_base64: str | None = None
    annotations: list[BoxOut]
    dropped_outside: int
    annotation_revision: int


class BatchOut(BaseModel):
    round: str
    seed: str
    crop_width: int
    crop_height: int
    annotation_revision: int
    samples: list[SampleOut]


class RoundOut(BaseModel):
    name: str
    seed: str
    crop_width: int
    crop_height: int
    created_at: str
    annotation_revision: int
    annotation_count: int
    sample_count: int


class RoundListOut(BaseModel):
    rounds: list[RoundOut]


class RevisionOut(BaseModel):
    annotation_revision: int


class CorrectionResult(BaseModel):
    sample_no: int
    revision: int
    box_count: int


class CorrectionOut(BaseModel):
    correction_id: str
    revision: int
    results: list[CorrectionResult]
    replayed: bool


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict] | None = None


class HealthOut(BaseModel):
    status: Literal["ok"]
    samples: int
    rounds: int
    annotation_revision: int
