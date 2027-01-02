"""Prizma training pipelines."""

import os

# Before mlflow is imported anywhere: no usage reports.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
