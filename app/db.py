"""SQLite persistence: annotated sample catalogue, rounds and round snapshots."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    sample_no   INTEGER PRIMARY KEY,
    filename    TEXT NOT NULL UNIQUE,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    sha256      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sample_annotations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_no   INTEGER NOT NULL REFERENCES samples(sample_no),
    label       TEXT NOT NULL,
    x1          INTEGER NOT NULL,
    y1          INTEGER NOT NULL,
    x2          INTEGER NOT NULL,
    y2          INTEGER NOT NULL,
    revision    INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_sample_annotations_sample
    ON sample_annotations(sample_no);

CREATE TABLE IF NOT EXISTS rounds (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    seed        TEXT NOT NULL,
    crop_width  INTEGER NOT NULL,
    crop_height INTEGER NOT NULL,
    created_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    annotation_rev INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

INSERT INTO meta(key, value) VALUES ('annotation_rev', '0')
    ON CONFLICT(key) DO NOTHING;

-- Idempotency log for batched corrections.
CREATE TABLE IF NOT EXISTS corrections (
    correction_id TEXT PRIMARY KEY,
    expected_rev  INTEGER NOT NULL,
    new_rev       INTEGER NOT NULL,
    payload       TEXT NOT NULL,
    result        TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- Frozen copy of the full annotation set at round open time.
CREATE TABLE IF NOT EXISTS round_annotations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id    INTEGER NOT NULL REFERENCES rounds(id) ON DELETE CASCADE,
    sample_no   INTEGER NOT NULL,
    label       TEXT NOT NULL,
    x1          INTEGER NOT NULL,
    y1          INTEGER NOT NULL,
    x2          INTEGER NOT NULL,
    y2          INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_round_annotations_round_sample
    ON round_annotations(round_id, sample_no);
"""

# Annotations above this magnitude (in pixels) are rejected as nonsense; the
# real bounds check is against the image size in validate_annotations().
MAX_COORDINATE = 1_000_000


class ConflictError(Exception):
    """Raised when a write cannot be applied because state changed underneath."""


@dataclass(frozen=True)
class Round:
    id: int
    name: str
    seed: str
    crop_width: int
    crop_height: int
    created_at: str
    annotation_rev: int


class Store:
    """Thread-safe SQLite access using one connection per operation.

    WAL mode plus ``BEGIN IMMEDIATE`` on write transactions keeps concurrent
    samplers read-only and fast while corrections are serialised.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._schema_lock = threading.Lock()

    # -- connection helpers -------------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
        finally:
            conn.close()

    def init(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._schema_lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(SCHEMA)

    # -- catalogue ----------------------------------------------------------

    def replace_catalogue(self, manifest: dict[str, Any]) -> None:
        """Load ``samples/manifest.json`` into the DB idempotently.

        Annotations are only (re)seeded when the sample's definition changed
        relative to what is stored, so trainer corrections are not wiped on
        every container start.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for entry in manifest["samples"]:
                    sample_no = int(entry["sample_no"])
                    row = conn.execute(
                        "SELECT sha256 FROM samples WHERE sample_no = ?", (sample_no,)
                    ).fetchone()
                    # Spec: annotations for round snapshots. A sample is only
                    # reseeded if it is new or its image changed.
                    if row is None or row["sha256"] != entry["sha256"]:
                        conn.execute(
                            """
                            INSERT INTO samples(sample_no, filename, width, height, sha256)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(sample_no) DO UPDATE SET
                                filename = excluded.filename,
                                width = excluded.width,
                                height = excluded.height,
                                sha256 = excluded.sha256
                            """,
                            (
                                sample_no,
                                entry["file"],
                                int(entry["width"]),
                                int(entry["height"]),
                                entry["sha256"],
                            ),
                        )
                        conn.execute(
                            "DELETE FROM sample_annotations WHERE sample_no = ?",
                            (sample_no,),
                        )
                        conn.executemany(
                            """
                            INSERT INTO sample_annotations
                                (sample_no, label, x1, y1, x2, y2, revision)
                            VALUES (?, ?, ?, ?, ?, ?, 0)
                            """,
                            [
                                (
                                    sample_no,
                                    a["label"],
                                    int(a["x1"]),
                                    int(a["y1"]),
                                    int(a["x2"]),
                                    int(a["y2"]),
                                )
                                for a in entry.get("annotations", [])
                            ],
                        )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_sample(self, sample_no: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM samples WHERE sample_no = ?", (sample_no,)
            ).fetchone()
        return dict(row) if row else None

    def list_samples(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM samples ORDER BY sample_no"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_annotations(self, sample_no: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return self._get_annotations(conn, sample_no)

    @staticmethod
    def _get_annotations(conn: sqlite3.Connection, sample_no: int) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT label, x1, y1, x2, y2 FROM sample_annotations
            WHERE sample_no = ? ORDER BY id
            """,
            (sample_no,),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- rounds -------------------------------------------------------------

    def create_round(
        self, name: str, seed: str, crop_width: int, crop_height: int
    ) -> Round:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM rounds WHERE name = ?", (name,)
                ).fetchone()
                if existing is not None:
                    conn.execute("ROLLBACK")
                    raise ConflictError(f"round name already exists: {name}")
                annotation_rev = self._read_revision(conn)
                cursor = conn.execute(
                    """
                    INSERT INTO rounds(name, seed, crop_width, crop_height, annotation_rev)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (name, seed, crop_width, crop_height, annotation_rev),
                )
                round_id = int(cursor.lastrowid)
                conn.execute(
                    """
                    INSERT INTO round_annotations(round_id, sample_no, label, x1, y1, x2, y2)
                    SELECT ?, sample_no, label, x1, y1, x2, y2
                    FROM sample_annotations
                    """,
                    (round_id,),
                )
                conn.execute("COMMIT")
            except ConflictError:
                raise
            except Exception:
                conn.execute("ROLLBACK")
                raise
            row = conn.execute(
                "SELECT * FROM rounds WHERE id = ?", (round_id,)
            ).fetchone()
        return _to_round(row)

    @staticmethod
    def _read_revision(conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = 'annotation_rev'"
        ).fetchone()
        return int(row["value"]) if row else 0

    def annotation_revision(self) -> int:
        with self._connect() as conn:
            return self._read_revision(conn)

    def get_round(self, name: str) -> Round | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rounds WHERE name = ?", (name,)
            ).fetchone()
        return _to_round(row) if row else None

    def list_rounds(self) -> list[Round]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM rounds ORDER BY id").fetchall()
        return [_to_round(r) for r in rows]

    def list_round_annotations(self, round_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT sample_no, label, x1, y1, x2, y2
                FROM round_annotations WHERE round_id = ?
                ORDER BY sample_no, id
                """,
                (round_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_round_annotations(
        self, round_id: int, sample_no: int
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT label, x1, y1, x2, y2 FROM round_annotations
                WHERE round_id = ? AND sample_no = ? ORDER BY id
                """,
                (round_id, sample_no),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- corrections --------------------------------------------------------

    def correct_annotations(
        self,
        correction_id: str,
        expected_rev: int,
        updates: list[dict[str, Any]],
    ) -> tuple[int, list[dict[str, Any]], bool]:
        """Atomically refine annotations of one or more samples.

        ``updates`` maps a sample number to its complete replacement box list.
        Every box is validated before the transaction commits; any out-of-bounds
        box aborts the whole batch ("退回整批").  The call is idempotent by
        ``correction_id``; replaying one returns the original result.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                applied = self._apply_correction(
                    conn, correction_id, expected_rev, updates
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return applied

    @staticmethod
    def _apply_correction(
        conn: sqlite3.Connection,
        correction_id: str,
        expected_rev: int,
        updates: list[dict[str, Any]],
    ) -> tuple[int, list[dict[str, Any]], bool]:
        current_rev = Store._read_revision(conn)

        replay = conn.execute(
            "SELECT * FROM corrections WHERE correction_id = ?", (correction_id,)
        ).fetchone()
        if replay is not None:
            if replay["payload"] != _canonical(updates):
                raise ConflictError(
                    "correction_id was already used with a different payload"
                )
            return int(replay["new_rev"]), json.loads(replay["result"]), True

        if expected_rev != current_rev:
            raise ConflictError(
                f"annotation revision mismatch: expected {expected_rev}, "
                f"current {current_rev}; reload and retry"
            )

        # Validate and normalise everything first.
        normalised: list[dict[str, Any]] = []
        seen: set[int] = set()
        for update in updates:
            sample_no = int(update["sample_no"])
            if sample_no in seen:
                raise ConflictError(f"sample {sample_no} listed twice in one batch")
            seen.add(sample_no)
            sample = conn.execute(
                "SELECT width, height FROM samples WHERE sample_no = ?", (sample_no,)
            ).fetchone()
            if sample is None:
                raise LookupError(f"sample {sample_no} not found")
            width, height = int(sample["width"]), int(sample["height"])
            boxes = []
            for index, box in enumerate(update["boxes"]):
                label = str(box["label"]).strip()
                if not label:
                    raise ValueError(f"sample {sample_no} box {index}: empty label")
                if len(label) > 64:
                    raise ValueError(f"sample {sample_no} box {index}: label too long")
                coords = []
                for key in ("x1", "y1", "x2", "y2"):
                    value = box[key]
                    if not isinstance(value, int):
                        raise ValueError(
                            f"sample {sample_no} box {index}: {key} must be an integer"
                        )
                    if abs(value) > MAX_COORDINATE:
                        raise ValueError(
                            f"sample {sample_no} box {index}: {key} out of range"
                        )
                    coords.append(value)
                x1, y1, x2, y2 = coords
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(
                        f"sample {sample_no} box {index}: box must have positive area"
                    )
                if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                    raise ValueError(
                        f"sample {sample_no} box {index}: box exceeds image bounds "
                        f"{width}x{height}"
                    )
                boxes.append(
                    {"label": label, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
                )
            normalised.append({"sample_no": sample_no, "boxes": boxes})

        new_rev = current_rev + 1
        for update in normalised:
            sample_no = update["sample_no"]
            conn.execute(
                "DELETE FROM sample_annotations WHERE sample_no = ?", (sample_no,)
            )
            conn.executemany(
                """
                INSERT INTO sample_annotations
                    (sample_no, label, x1, y1, x2, y2, revision)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (sample_no, b["label"], b["x1"], b["y1"], b["x2"], b["y2"], new_rev)
                    for b in update["boxes"]
                ],
            )
        conn.execute(
            """
            INSERT INTO meta(key, value) VALUES ('annotation_rev', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(new_rev),),
        )
        result = [
            {"sample_no": u["sample_no"], "revision": new_rev, "box_count": len(u["boxes"])}
            for u in normalised
        ]
        conn.execute(
            """
            INSERT INTO corrections(correction_id, expected_rev, new_rev, payload, result)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                correction_id,
                expected_rev,
                new_rev,
                _canonical(updates),
                json.dumps(result, sort_keys=True),
            ),
        )
        return new_rev, result, False


def _canonical(updates: list[dict[str, Any]]) -> str:
    return json.dumps(updates, sort_keys=True, separators=(",", ":"))


def _to_round(row: sqlite3.Row) -> Round:
    return Round(
        id=int(row["id"]),
        name=row["name"],
        seed=row["seed"],
        crop_width=int(row["crop_width"]),
        crop_height=int(row["crop_height"]),
        created_at=row["created_at"],
        annotation_rev=int(row["annotation_rev"]),
    )
