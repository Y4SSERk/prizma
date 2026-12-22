"""A one-page labelling tool on http://127.0.0.1:8765 (standard library only).

`python -m prizma_ml.label` serves it; `python -m prizma_ml.label kappa` reports the agreement
between the blind human labels and the LLM's suggestions. Every answer is saved at once.
"""

import argparse
import contextlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from prizma_ml.paths import CHUNKS, LABELS, params, read_rows
from prizma_ml.schemas import LEVELS
from prizma_ml.suggest import SUGGESTIONS

HOST, PORT = "127.0.0.1", 8765
BLIND = 50
COLUMNS = ["chunk_hash", "label", "suggested", "blind"]
PAGE = Path(__file__).with_name("label.html")


class Session:
    def __init__(self, chunks: pd.DataFrame, suggestions: dict[str, str], path: Path, seed: int):
        order = np.random.default_rng(seed).permutation(len(chunks))
        self.items = chunks.iloc[order].to_dict("records")
        self.blind = {c["chunk_hash"] for c in self.items[:BLIND]}
        self.suggestions = suggestions
        self.path = path
        self.skipped_path = path.with_name("skipped.txt")
        self.lock = Lock()
        self.labels: dict[str, str] = {}
        if path.exists():
            saved = pd.read_csv(path)
            self.labels = dict(zip(saved["chunk_hash"], saved["label"], strict=True))
        self.skipped: set[str] = set()
        if self.skipped_path.exists():
            self.skipped = set(self.skipped_path.read_text(encoding="utf-8").split())

    def _item(self, chunk: dict) -> dict:
        key = chunk["chunk_hash"]
        blind = key in self.blind
        return {
            "id": key,
            "heading": chunk["heading"],
            "text": chunk["text"],
            "pdf": chunk["pdf_id"],
            "blind": blind,
            "suggested": None if blind else self.suggestions.get(key),
            "label": "skip" if key in self.skipped else self.labels.get(key),
        }

    def state(self) -> dict:
        with self.lock:
            return {"items": [self._item(c) for c in self.items]}

    def answer(self, key: str, label: str) -> None:
        if key not in {c["chunk_hash"] for c in self.items} or label not in [*LEVELS, "skip"]:
            raise ValueError("unknown chunk or label")
        with self.lock:
            self.labels.pop(key, None)
            self.skipped.discard(key)
            if label == "skip":
                self.skipped.add(key)
            else:
                self.labels[key] = label
            self._save()

    def _save(self) -> None:
        rows = [
            (k, v, self.suggestions.get(k), k in self.blind) for k, v in sorted(self.labels.items())
        ]
        tmp = self.path.with_suffix(".tmp")
        pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp, index=False, lineterminator="\n")
        tmp.replace(self.path)
        text = "".join(f"{k}\n" for k in sorted(self.skipped))
        self.skipped_path.write_text(text, encoding="utf-8", newline="\n")


def make_handler(session: Session, port: int):
    allowed = {f"{HOST}:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _local(self) -> bool:
            """Refuse requests another website makes the browser send."""
            origin = self.headers.get("Origin")
            ok = self.headers.get("Host") in allowed and (
                origin is None or origin.removeprefix("http://") in allowed
            )
            if not ok:
                self._send(403, b"{}")
            return ok

        def do_GET(self) -> None:
            if not self._local():
                return
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/state":
                self._send(200, json.dumps(session.state()).encode())
            else:
                self._send(404, b"{}")

        def do_POST(self) -> None:
            size = self.headers.get("Content-Length", "0")
            raw = self.rfile.read(min(int(size), 1000)) if size.isdigit() else b""
            if not self._local():
                return
            try:
                body = json.loads(raw)
                session.answer(body["id"], body["label"])
            except (ValueError, KeyError, TypeError):
                self._send(400, b"{}")
                return
            self._send(200, b"{}")

        def log_message(self, *args) -> None:
            pass

    return Handler


def kappa(labels: pd.DataFrame) -> dict:
    blind = labels[labels["blind"] & labels["suggested"].notna()]
    if len(blind) < 2:
        return {"blind_labels": len(blind)}
    return {
        "blind_labels": len(blind),
        "agreement": round(float((blind["label"] == blind["suggested"]).mean()), 3),
        "cohen_kappa": round(
            float(cohen_kappa_score(blind["label"], blind["suggested"], labels=LEVELS)), 3
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.label")
    parser.add_argument("command", nargs="?", default="serve", choices=["serve", "kappa"])
    if parser.parse_args().command == "kappa":
        print(json.dumps(kappa(pd.read_csv(LABELS)), indent=1))
        return 0
    suggestions = {}
    if SUGGESTIONS.exists():
        suggestions = dict(pd.read_csv(SUGGESTIONS).itertuples(index=False, name=None))
    session = Session(read_rows(CHUNKS), suggestions, LABELS, params, read_rows()["seed"])
    server = ThreadingHTTPServer((HOST, PORT), make_handler(session, PORT))
    print(f"Label at http://{HOST}:{PORT}  (Ctrl+C to stop; every answer is saved)", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
