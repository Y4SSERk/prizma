"""Results of the last monitoring run, exposed as Prometheus gauges.

The Airflow DAG computes drift and delayed metrics, then posts them here, so Prometheus needs no
push gateway. They are kept in a file: a restart must not clear a firing alert.
"""

import json
from pathlib import Path

from prometheus_client import Gauge

from inference_service.schemas import MonitoringIn

DRIFT = Gauge("prizma_drift_score", "PSI against the training data", ["model", "feature"])
DELAYED = Gauge("prizma_delayed_metric", "Quality on late labels", ["model", "metric"])


class MonitoringState:
    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            self._publish(MonitoringIn.model_validate_json(path.read_bytes()))
        except (OSError, ValueError):  # first start, or a damaged file: wait for the next run
            return

    @staticmethod
    def _publish(report: MonitoringIn) -> None:
        DRIFT.clear()
        DELAYED.clear()
        for d in report.drift:
            DRIFT.labels(d.model, d.feature).set(d.score)
        for m in report.delayed:
            DELAYED.labels(m.model, m.metric).set(m.value)

    def update(self, report: MonitoringIn) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report.model_dump()), encoding="utf-8")
        tmp.replace(self.path)
        self._publish(report)
