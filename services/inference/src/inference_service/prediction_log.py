"""SQLite prediction log (WAL, single replica): every prediction with its model version.

``label`` stays NULL until delayed evaluation joins the real outcome by ``id``. Rows written by
``make simulate-drift`` are marked ``simulated`` and left out of normal monitoring.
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
    label         TEXT,
    simulated     INTEGER NOT NULL DEFAULT 0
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
        columns = {r[1] for r in self._conn.execute("PRAGMA table_info(predictions)")}
        if "simulated" not in columns:  # a log written before week 7
            self._conn.execute(
                "ALTER TABLE predictions ADD COLUMN simulated INTEGER NOT NULL DEFAULT 0"
            )
        self._conn.commit()

    def write(
        self,
        model: str,
        version: str,
        rows: Sequence[PredictionRow],
        latency_ms: float,
        simulated: bool = False,
    ) -> list[str]:
        """Insert one row per prediction; ``latency_ms`` is the whole batch's. Returns ids."""
        ids = [uuid.uuid4().hex for _ in rows]
        now = time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT INTO predictions (id, ts, model_name, model_version, input_hash,"
                " features_json, prediction, latency_ms, simulated)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                        int(simulated),
                    )
                    for id_, r in zip(ids, rows, strict=True)
                ],
            )
        return ids

    def read(
        self, model: str, since: float, simulated: bool = False, limit: int = 5000
    ) -> list[dict[str, Any]]:
        """The newest rows first; with ``simulated``, only the simulated ones."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, model_version, features_json, prediction, label FROM predictions"
                " WHERE model_name = ? AND ts >= ? AND simulated = ? ORDER BY ts DESC LIMIT ?",
                (model, since, int(simulated), limit),
            ).fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "model_version": r[2],
                "features": json.loads(r[3]),
                "prediction": json.loads(r[4]),
                "label": r[5],
            }
            for r in rows
        ]

    def set_labels(self, labels: Sequence[tuple[str, str]]) -> int:
        """Join real outcomes onto predictions by id; unknown ids are ignored."""
        with self._lock, self._conn:
            return self._conn.executemany(
                "UPDATE predictions SET label = ? WHERE id = ?", [(v, i) for i, v in labels]
            ).rowcount

    def prune(self, older_than_days: float) -> int:
        """The log must not fill the disk: a DIKW row holds a 384-number embedding."""
        with self._lock, self._conn:
            return self._conn.execute(
                "DELETE FROM predictions WHERE ts < ?", (time.time() - older_than_days * 86400,)
            ).rowcount

    def close(self) -> None:
        with self._lock:
            self._conn.close()
