"""Download the two pretrained int8 ONNX models into ./models (git-ignored).

Pinned revisions, checked against their sha256. The inference Dockerfile pins the same files.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

EMBEDDER = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
NLI = (
    "https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/"
    "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
)
FILES = {
    "embedder/model_quint8_avx2.onnx": (
        f"{EMBEDDER}/onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    ),
    "embedder/tokenizer.json": (
        f"{EMBEDDER}/tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    "nli/model_quint8_avx2.onnx": (
        f"{NLI}/onnx/model_quint8_avx2.onnx",
        "44391a5241a62e0083c1a8899a71e69a092b95aea5ba89e14062925468eceac7",
    ),
    "nli/tokenizer.json": (
        f"{NLI}/tokenizer.json",
        "82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6",
    ),
}


def main() -> int:
    root = Path(__file__).resolve().parents[1] / "models"
    for name, (url, sha256) in FILES.items():
        path = root / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            print(f"{name}: present")
            continue
        with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 (fixed https URLs)
            data = resp.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            print(f"{name}: sha256 mismatch, not saved", file=sys.stderr)
            return 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"{name}: downloaded ({len(data) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
