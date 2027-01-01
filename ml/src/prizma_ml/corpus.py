"""Training PDFs -> a sample of chunks to label.

python -m prizma_ml.corpus fetch    # download the PDFs listed in corpus.json
python -m prizma_ml.corpus prepare  # DVC stage: PDFs -> build/chunks.jsonl
"""

import argparse
import hashlib
import json

import httpx
import numpy as np
import pandas as pd

from content_service.pipeline.chunking import build_chunks, to_blocks
from content_service.pipeline.pdf import extract_pages
from prizma_ml.paths import CHUNKS, CORPUS, MANIFEST, params, write_rows
from prizma_ml.schemas import CHUNKS_SCHEMA

MAX_PAGES = 600  # training texts may be longer than a user upload


def manifest() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["pdfs"]


def fetch() -> int:
    CORPUS.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for pdf in manifest():
            path = CORPUS / f"{pdf['id']}.pdf"
            if path.exists() and _sha(path.read_bytes()) == pdf["sha256"]:
                print(f"{pdf['id']}: present")
                continue
            resp = client.get(pdf["source_url"])
            resp.raise_for_status()
            if _sha(resp.content) != pdf["sha256"]:
                print(f"{pdf['id']}: sha256 mismatch, not saved")
                return 1
            path.write_bytes(resp.content)
            print(f"{pdf['id']}: downloaded")
    return 0


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sample(chunks: pd.DataFrame, total: int, max_per_pdf: int, seed: int) -> pd.DataFrame:
    """Up to ``max_per_pdf`` random chunks per PDF, then an even cut down to ``total``.

    Short books keep everything; the cut comes from the largest groups.
    """
    rng = np.random.default_rng(seed)
    shuffled = chunks.iloc[rng.permutation(len(chunks))].copy()
    shuffled["rank"] = shuffled.groupby("pdf_id").cumcount()
    picked = shuffled[shuffled["rank"] < max_per_pdf]
    picked = picked.sort_values(["rank", "pdf_id"], kind="stable").head(total)
    return picked.drop(columns="rank").sort_values(["pdf_id", "chunk_hash"], ignore_index=True)


def passages(only: set[str] | None = None) -> pd.DataFrame:
    """Every passage long enough to judge, of all the PDFs or of those named."""
    cfg = params()
    rows = []
    for pdf in manifest():
        if only is not None and pdf["id"] not in only:
            continue
        data = (CORPUS / f"{pdf['id']}.pdf").read_bytes()
        if _sha(data) != pdf["sha256"]:
            raise SystemExit(f"{pdf['id']}: file does not match corpus.json")
        rows.extend(
            {"chunk_hash": c.chunk_hash, "pdf_id": pdf["id"], "heading": c.heading, "text": c.text}
            for c in build_chunks(to_blocks(extract_pages(data, MAX_PAGES, visible_only=False)))
            if c.token_estimate >= cfg["sample"]["min_tokens"]
        )
    return pd.DataFrame(rows).drop_duplicates("chunk_hash")


def prepare() -> pd.DataFrame:
    cfg, chunks = params(), passages()
    picked = sample(chunks, cfg["sample"]["chunks"], cfg["sample"]["max_per_pdf"], cfg["seed"])
    picked = CHUNKS_SCHEMA.validate(picked)
    write_rows(picked, CHUNKS)
    print(f"{len(picked)} chunks from {picked['pdf_id'].nunique()} PDFs ({len(chunks)} available)")
    print(picked["pdf_id"].value_counts().to_string())
    return picked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.corpus")
    parser.add_argument("command", choices=["fetch", "prepare"])
    raise SystemExit(fetch() if parser.parse_args().command == "fetch" else (prepare(), 0)[1])
