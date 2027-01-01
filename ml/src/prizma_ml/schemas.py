"""Pandera schemas: a data problem stops the pipeline before any training."""

import pandera.pandas as pa

LEVELS = ["data", "information", "knowledge", "wisdom"]
SPLIT_NAMES = ["train", "val", "test"]
_HASH = pa.Check.str_matches(r"^[0-9a-f]{64}$")

CHUNK_COLUMNS = {
    "chunk_hash": pa.Column(str, _HASH, unique=True),
    "pdf_id": pa.Column(str, pa.Check.str_length(min_value=1)),
    "heading": pa.Column(str, nullable=True),
    "text": pa.Column(str, pa.Check.str_length(min_value=40, max_value=8000)),
}
CHUNKS_SCHEMA = pa.DataFrameSchema(CHUNK_COLUMNS, strict=True)

LABELS_SCHEMA = pa.DataFrameSchema(
    {
        "chunk_hash": pa.Column(str, _HASH, unique=True),
        "label": pa.Column(str, pa.Check.isin(LEVELS)),
        "suggested": pa.Column(str, pa.Check.isin(LEVELS), nullable=True),
        "blind": pa.Column(bool),  # labelled before seeing the LLM's suggestion
        # llm: an accepted suggestion that no person has confirmed.
        "source": pa.Column(str, pa.Check.isin(["human", "llm"])),
    },
    strict=True,
)


def _no_pdf_in_two_splits(df) -> bool:
    return bool((df.groupby("pdf_id")["split"].nunique() == 1).all())


DATASET_SCHEMA = pa.DataFrameSchema(
    {
        **CHUNK_COLUMNS,
        "label": pa.Column(str, pa.Check.isin(LEVELS)),
        "split": pa.Column(str, pa.Check.isin(SPLIT_NAMES)),
    },
    checks=[
        pa.Check(_no_pdf_in_two_splits, error="a PDF appears in two splits"),
        pa.Check(lambda df: set(df["split"]) == set(SPLIT_NAMES), error="every split needs rows"),
        pa.Check(
            lambda df: set(df.loc[df["split"] == "train", "label"]) == set(LEVELS),
            error="train must contain every level",
        ),
    ],
    strict=True,
)
