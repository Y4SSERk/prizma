"""DVC stage: chunks + labels -> one validated dataset with a grouped, stratified split.

The split is made once and written to ``labels/splits.json`` (in Git). Later runs reuse it, and new
PDFs go to train: the test set stays frozen.
"""

import itertools
import json

import numpy as np
import pandas as pd

from prizma_ml.paths import CHUNKS, DATASET, LABELS, SPLITS, params, read_rows, write_rows
from prizma_ml.schemas import DATASET_SCHEMA, LABELS_SCHEMA, LEVELS


def make_splits(df: pd.DataFrame, val: float, test: float, seed: int) -> dict[str, str]:
    """Assign whole PDFs to val/test so sizes and level shares are as close as possible.

    Stratifying whole groups has no closed form; with ~12 PDFs every choice of up to 3 val and
    3 test PDFs is scored. Ties are broken by the seeded order.
    """
    counts = df.groupby(["pdf_id", "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=LEVELS, fill_value=0)
    pdfs = list(np.random.default_rng(seed).permutation(counts.index))
    table = {p: counts.loc[p].to_numpy(dtype=float) for p in pdfs}
    total = sum(table.values())

    def cost(group: tuple[str, ...], share: float) -> float:
        got = sum(table[p] for p in group)
        # Distance to the ideal per-level count, relative so that rare levels weigh as much.
        return float((np.abs(got - share * total) / np.maximum(share * total, 1)).sum())

    def options(names: list[str], share: float):
        for size in (1, 2, 3):
            for group in itertools.combinations(names, size):
                yield cost(group, share), group

    tests = sorted(options(pdfs, test), key=lambda o: o[0])[:50]
    best = None
    for test_cost, test_group in tests:
        rest = [p for p in pdfs if p not in test_group]
        for val_cost, val_group in options(rest, val):
            left = [p for p in rest if p not in val_group]
            if not left or (sum(table[p] for p in left) == 0).any():
                continue  # train must keep every level
            if best is None or test_cost + val_cost < best[0]:
                best = (test_cost + val_cost, test_group, val_group)
    if best is None:
        raise SystemExit("cannot split: some level occurs in too few PDFs")
    return {
        str(p): "test" if p in best[1] else "val" if p in best[2] else "train" for p in sorted(pdfs)
    }


def build() -> pd.DataFrame:
    cfg = params()
    chunks = read_rows(CHUNKS)
    labels = LABELS_SCHEMA.validate(pd.read_csv(LABELS, dtype={"suggested": "str"}))
    df = chunks.merge(labels[["chunk_hash", "label"]], on="chunk_hash", validate="1:1")
    if len(df) < len(chunks):
        print(f"warning: {len(chunks) - len(df)} chunks have no label yet and are left out")
    if SPLITS.exists():
        splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    else:
        splits = make_splits(df, cfg["split"]["val"], cfg["split"]["test"], cfg["seed"])
        SPLITS.write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8", newline="\n")
    df["split"] = [splits.get(p, "train") for p in df["pdf_id"]]
    df = DATASET_SCHEMA.validate(df)
    write_rows(df, DATASET)
    print(pd.crosstab(df["split"], df["label"]).to_string())
    return df


if __name__ == "__main__":
    build()
