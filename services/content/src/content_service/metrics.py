"""Worker metrics (spec section 8), served on WORKER_METRICS_PORT."""

from collections.abc import Mapping
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

LLM_TOKENS = Counter("prizma_llm_tokens", "LLM tokens", ["node", "type"])
FIRST_CONTENT = Histogram(
    "prizma_time_to_first_content_seconds",
    "Upload to the first section readable",
    buckets=(5, 10, 15, 20, 30, 45, 60, 90, 120, 300),
)
FORMATS = Counter("prizma_formats", "Formats served by a job", ["source"])
CACHE_HITS = Gauge("prizma_cache_hit_ratio", "Share of formats found in the cache since start")
FAITHFULNESS = Counter("prizma_formats_checked", "Formats checked against the PDF", ["result"])
JOBS = Counter("prizma_jobs", "Finished jobs", ["kind", "outcome"])
JOB_SECONDS = Histogram(
    "prizma_job_seconds", "Job run time", ["kind"], buckets=(1, 5, 10, 20, 30, 60, 120, 300, 600)
)

_seen = {"cache": 0, "generated": 0}


def count_tokens(node: str, call: Mapping[str, Any] | None) -> None:
    for kind in ("prompt", "completion", "cached"):
        LLM_TOKENS.labels(node, kind).inc((call or {}).get(f"{kind}_tokens") or 0)


def count_formats(summary: Mapping[str, Any]) -> None:
    count_tokens("formats", summary)
    for source, key in (("cache", "cached"), ("generated", "generated")):
        FORMATS.labels(source).inc(summary[key])
        _seen[source] += summary[key]
    if total := sum(_seen.values()):
        CACHE_HITS.set(_seen["cache"] / total)
    FAITHFULNESS.labels("flagged").inc(summary["flagged"])
    FAITHFULNESS.labels("supported").inc(summary["checked"] - summary["flagged"])
