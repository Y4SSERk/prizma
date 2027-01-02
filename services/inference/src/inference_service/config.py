from pathlib import Path

from pydantic import SecretStr

from prizma_common.settings import PrizmaSettings


class InferenceSettings(PrizmaSettings):
    service_name: str = "inference"

    # Pretrained int8 ONNX models: <dir>/embedder and <dir>/nli (scripts/fetch_models.py).
    pretrained_dir: Path = Path("models")
    onnx_threads: int = 2  # per model; the rest of the CPU answers people

    # Volume: predictions.db (SQLite, WAL) and the local copy of promoted models.
    data_dir: Path = Path("data/inference")

    # API keys: the active hashes come from core-service, fetched with our own keys:read key.
    core_url: str = "http://core:8000"
    inference_core_api_key: SecretStr = SecretStr("")
    api_key_refresh_seconds: float = 60.0
    # If core stays unreachable this long, stop trusting the last list (revocations unknown).
    api_key_max_stale_seconds: float = 900.0

    prediction_log_days: float = 60.0  # older predictions are deleted

    # MLflow registry (ml profile, usually off): empty disables polling.
    mlflow_url: str = ""
    model_refresh_seconds: float = 30.0
