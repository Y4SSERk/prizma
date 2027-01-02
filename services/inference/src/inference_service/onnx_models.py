"""Pretrained int8 ONNX models on CPU: sentence embeddings and NLI. No PyTorch."""

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer, Truncation

ort.disable_telemetry_events()

EMBEDDING_DIM = 384
WINDOW_TOKENS = 256  # the embedder's training length
MAX_WINDOWS = 6  # enough for the longest accepted text of normal prose
NLI_MAX_TOKENS = 512
MODEL_FILE = "model_quint8_avx2.onnx"

EMBEDDER_VERSION = "all-MiniLM-L6-v2-quint8@1110a243/w256"
NLI_VERSION = "nli-MiniLM2-L6-H768-quint8@b95119ce"
NLI_LABELS = ("contradiction", "entailment", "neutral")

# One run at a time over both models: bounded memory, and the other services keep their share of
# the CPU while lessons are checked. A run takes milliseconds, so nobody waits for a whole batch.
_one_at_a_time = threading.Lock()


def make_session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    # By default idle threads spin between two runs, and take the CPU from the other services.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    # The arena keeps the largest input ever seen allocated; the container has 448 MB in all.
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class _Encoder:
    """Runs one sequence at a time: on CPU, padded batches are slower and use more memory."""

    def __init__(self, directory: Path, max_tokens: int | None, threads: int) -> None:
        tokenizer = Tokenizer.from_file(directory / "tokenizer.json")
        tokenizer.truncation = Truncation(max_length=max_tokens) if max_tokens else None
        tokenizer.padding = None
        self.tokenizer = tokenizer.compile()
        self.session = make_session(directory / MODEL_FILE, threads)
        self.inputs = {i.name for i in self.session.get_inputs()}

    def run(self, ids: Sequence[int]) -> np.ndarray:
        row = np.array([ids], dtype=np.int64)
        feed = {"input_ids": row, "attention_mask": np.ones_like(row)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(row)
        with _one_at_a_time:
            return self.session.run(None, feed)[0][0]


class Embedder:
    version = EMBEDDER_VERSION

    def __init__(self, directory: Path, threads: int = 4) -> None:
        self._encoder = _Encoder(directory, None, threads)
        cls, sep = self._encoder.tokenizer.encode("").ids
        self._cls, self._sep = cls, sep

    def _embed_one(self, text: str) -> np.ndarray:
        """Mean over the tokens of every window, so the end of a long text counts too."""
        ids = self._encoder.tokenizer.encode(text, add_special_tokens=False).ids
        size = WINDOW_TOKENS - 2
        windows = [ids[i : i + size] for i in range(0, len(ids), size)][:MAX_WINDOWS] or [[]]
        total = np.zeros(EMBEDDING_DIM, dtype=np.float64)
        for window in windows:
            total += self._encoder.run([self._cls, *window, self._sep]).sum(axis=0)
        return total / max(float(np.linalg.norm(total)), 1e-9)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalised rows (dot product = cosine)."""
        return np.asarray([self._embed_one(t) for t in texts], dtype=np.float32)


class NliModel:
    version = NLI_VERSION

    def __init__(self, directory: Path, threads: int = 4) -> None:
        self._encoder = _Encoder(directory, NLI_MAX_TOKENS, threads)

    def predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Probabilities per (premise, hypothesis), columns in ``NLI_LABELS`` order."""
        encoded = self._encoder.tokenizer.encode_batch(list(pairs))
        logits = np.asarray([self._encoder.run(e.ids) for e in encoded], dtype=np.float64)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)
