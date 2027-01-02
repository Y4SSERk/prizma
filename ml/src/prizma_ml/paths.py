import json
import os
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(os.environ.get("PRIZMA_ML_ROOT", Path(__file__).resolve().parents[2]))
MODELS = ROOT.parent / "models"

MANIFEST = ROOT / "corpus.json"  # in Git: source, licence and sha256 of every training PDF
CORPUS = ROOT / "corpus"  # DVC / fetched, never in Git
LABELS = ROOT / "labels" / "dikw.csv"  # in Git: chunk hashes and labels, no course text
SPLITS = ROOT / "labels" / "splits.json"  # in Git: which PDF is in which split (test is frozen)
BUILD = ROOT / "build"  # DVC stage outputs
CHUNKS = BUILD / "chunks.jsonl"
DATASET = BUILD / "dataset.jsonl"
BUNDLE = BUILD / "bundle"
METRICS = ROOT / "metrics.json"

KT_RAW = ROOT / "data" / "assistments2009.csv"  # fetched, never in Git
KT_DATASET = BUILD / "kt.npz"
KT_BUNDLE = BUILD / "kt_bundle"
KT_METRICS = ROOT / "metrics_kt.json"

GRADE_RAW = ROOT / "data" / "asap_sas.xlsx"  # fetched, never in Git
GRADE_DATASET = BUILD / "grade.npz"
GRADE_BUNDLE = BUILD / "grade_bundle"
GRADE_METRICS = ROOT / "metrics_grade.json"

REVIEW_RAW = ROOT / "data" / "duolingo_traces.csv.gz"  # downloaded by hand, then thinned
REVIEW_DATASET = BUILD / "review.npz"
REVIEW_BUNDLE = BUILD / "review_bundle"
REVIEW_METRICS = ROOT / "metrics_review.json"


def params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


def write_rows(df: pd.DataFrame, path: Path) -> None:
    """JSON Lines: readable, and no Parquet engine to install."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = df.to_json(orient="records", lines=True, force_ascii=False)
    path.write_text(text, encoding="utf-8", newline="\n")


def read_rows(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    return pd.DataFrame(rows).astype({"heading": "str"})
