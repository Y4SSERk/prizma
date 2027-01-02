"""The promoted models (DIKW tagger, mastery, grader, review timing), from MLflow.

MLflow runs only in the ``ml`` profile, so every champion is copied to the data volume and served
from there while MLflow is off. A plain httpx client covers the calls needed; the mlflow package
would add its weight to the image for that.

A bundle is ``model.onnx`` + ``meta.json`` (classes, sha256 and what the input must be: the
embedder for DIKW, the feature list for the others).
"""

import asyncio
import hashlib
import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort

from inference_service.onnx_models import EMBEDDER_VERSION, EMBEDDING_DIM, make_session
from prizma_common import grading, kt, reviews

log = logging.getLogger(__name__)

FILES = ("model.onnx", "meta.json")
ARTIFACT_DIR = "bundle"
MAX_BUNDLE_BYTES = 20 * 1024 * 1024
FEATURE_LISTS = {"kt": kt.FEATURES, "grade": grading.FEATURES, "review": reviews.FEATURES}


class BundleError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class TabularModel:
    name: str
    version: str
    classes: tuple[str, ...]
    session: ort.InferenceSession

    @classmethod
    def load(cls, name: str, version: str, directory: Path) -> "TabularModel":
        try:
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            onnx_file = directory / "model.onnx"
            if hashlib.sha256(onnx_file.read_bytes()).hexdigest() != meta["onnx_sha256"]:
                raise BundleError("model.onnx does not match its recorded sha256")
            if "features" in meta:
                expected = FEATURE_LISTS.get(name)
                if tuple(meta["features"]) != expected:
                    raise BundleError("trained on a different feature list")
                width = len(expected)
            elif meta["embedder"] == EMBEDDER_VERSION:
                width = EMBEDDING_DIM
            else:
                raise BundleError(f"trained on embedder {meta['embedder']}, not {EMBEDDER_VERSION}")
            model = cls(name, version, tuple(meta["classes"]), make_session(onnx_file, 1))
            probs = model.predict(np.zeros((1, width), dtype=np.float32))
        except BundleError:
            raise
        except Exception as exc:  # a broken artifact must never take the service down
            raise BundleError(f"{type(exc).__name__}: {exc}") from exc
        if probs.shape != (1, len(model.classes)):
            raise BundleError(f"model returns {probs.shape}, expected {len(model.classes)} columns")
        return model

    def predict(self, x: np.ndarray) -> np.ndarray:
        """One column per class. Classifiers also return their label, first: it is not read."""
        name, output = self.session.get_inputs()[0].name, self.session.get_outputs()[-1].name
        return self.session.run([output], {name: x.astype(np.float32)})[0]


class ModelRegistry:
    def __init__(self, client: httpx.AsyncClient, mlflow_url: str, cache_dir: Path) -> None:
        self.client = client
        self.mlflow_url = mlflow_url.rstrip("/")
        self.cache_dir = cache_dir
        self.models: dict[str, TabularModel] = {}

    def load_cached(self, name: str) -> bool:
        """Serve the last champion copied to disk (service restart, MLflow off)."""
        pointer = self.cache_dir / name / "current"
        try:
            version = pointer.read_text(encoding="utf-8").strip()
        except OSError:
            return False
        try:
            self.models[name] = TabularModel.load(name, version, self.cache_dir / name / version)
        except BundleError as exc:
            log.error("cached model unusable", extra={"model": name, "error": str(exc)})
            return False
        log.info("model loaded from local copy", extra={"model": name, "version": version})
        return True

    async def refresh(self, name: str) -> bool:
        """Switch to the current ``@champion`` if it changed. True when a new one is live."""
        if not self.mlflow_url:
            return False
        try:
            version, run_id = await self._champion(name)
            current = self.models.get(name)
            if version is None or (current is not None and current.version == version):
                return False
            target = self.cache_dir / name / version
            if not all((target / f).exists() for f in FILES):
                await self._download(run_id, target)
            model = await asyncio.to_thread(TabularModel.load, name, version, target)
        except (httpx.HTTPError, BundleError, KeyError, ValueError, OSError) as exc:
            # Expected while the ml profile is off; the current model keeps serving.
            log.info("model refresh skipped", extra={"model": name, "error": str(exc)})
            return False
        self.models[name] = model
        await asyncio.to_thread(self._point_to, name, version)
        log.info("model switched", extra={"model": name, "version": version})
        return True

    async def refresh_all(self, names: Sequence[str]) -> bool:
        return any(await asyncio.gather(*(self.refresh(n) for n in names)))

    async def _champion(self, name: str) -> tuple[str | None, str]:
        resp = await self.client.get(
            f"{self.mlflow_url}/api/2.0/mlflow/registered-models/alias",
            params={"name": name, "alias": "champion"},
        )
        if resp.status_code in (400, 404):  # nothing registered or promoted yet
            return None, ""
        resp.raise_for_status()
        found = resp.json()["model_version"]
        return str(int(found["version"])), found["run_id"]

    async def _download(self, run_id: str, target: Path) -> None:
        resp = await self.client.get(
            f"{self.mlflow_url}/api/2.0/mlflow/runs/get", params={"run_id": run_id}
        )
        resp.raise_for_status()
        uri = resp.json()["run"]["info"]["artifact_uri"]
        if not uri.startswith("mlflow-artifacts:/"):
            raise BundleError(f"unsupported artifact store: {uri.split(':')[0]}")
        root = uri.removeprefix("mlflow-artifacts:").strip("/")
        files: dict[str, bytes] = {}
        for file in FILES:
            resp = await self.client.get(
                f"{self.mlflow_url}/api/2.0/mlflow-artifacts/artifacts/{root}/{ARTIFACT_DIR}/{file}"
            )
            resp.raise_for_status()
            if len(resp.content) > MAX_BUNDLE_BYTES:
                raise BundleError(f"{file} is too large")
            files[file] = resp.content
        await asyncio.to_thread(self._store, target, files)

    @staticmethod
    def _store(target: Path, files: dict[str, bytes]) -> None:
        partial = target.with_name(target.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        for name, content in files.items():
            (partial / name).write_bytes(content)
        shutil.rmtree(target, ignore_errors=True)
        partial.rename(target)

    def _point_to(self, name: str, version: str) -> None:
        pointer = self.cache_dir / name / "current"
        tmp = pointer.with_suffix(".tmp")
        tmp.write_text(version, encoding="utf-8")
        tmp.replace(pointer)
