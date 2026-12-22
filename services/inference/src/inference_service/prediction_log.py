"""SQLite prediction log (WAL, single replica): every prediction with its model version.

``label`` stays NULL until delayed evaluation (week 7) joins the real outcome by ``id``.
Features are numeric only: course text is never stored here.
"""

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            TEXT PRIMARY KEY,
    ts            REAL NOT NULL,
    model_name    TEXT NOT NULL,
    model_version TEXT NOT NULL,
    input_hash    TEXT NOT NULL,
    features_json TEXT NOT NULL,
    prediction    TEXT NOT NULL,
    latency_ms    REAL NOT NULL,
    label         TEXT
);
CREATE INDEX IF NOT EXISTS ix_predictions_model_ts ON predictions (model_name, ts);
"""


@dataclass(frozen=True, slots=True)
class PredictionRow:
    input_hash: str
    features: dict[str, Any]
    prediction: dict[str, Any]


class PredictionLog:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # one connection, written from worker threads
        self._conn = sqlite3.connect(path, check_same_thread=False, timeout=5)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def write(
        self, model: str, version: str, rows: Sequence[PredictionRow], latency_ms: float
    ) -> list[str]:
        """Insert one row per prediction; ``latency_ms`` is the whole batch's. Returns ids."""
        ids = [uuid.uuid4().hex for _ in rows]
        now = time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT INTO predictions (id, ts, model_name, model_version, input_hash,"
                " features_json, prediction, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        id_,
                        now,
                        model,
                        version,
                        r.input_hash,
                        json.dumps(r.features),
                        json.dumps(r.prediction),
                        round(latency_ms, 2),
                    )
                    for id_, r in zip(ids, rows, strict=True)
                ],
            )
        return ids

    def close(self) -> None:
        with self._lock:
            self._conn.close()
