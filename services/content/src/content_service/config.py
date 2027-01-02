from functools import lru_cache

from pydantic import Field, SecretStr

from prizma_common.settings import PrizmaSettings


class ContentSettings(PrizmaSettings):
    service_name: str = "content"
    database_url: str = Field(
        default="postgresql+asyncpg://prizma:prizma@localhost:5432/prizma",
        description="SQLAlchemy async URL; always set it through the environment.",
    )
    db_pool_size: int = 5

    # Upload limits (spec F05 / section 5).
    max_upload_bytes: int = 50 * 1024 * 1024
    events_max_seconds: float = 600  # shorter than a token lives: access is checked again
    max_pages: int = 600

    # Worker / job queue.
    worker_poll_seconds: float = 0.5
    job_lease_seconds: int = 600
    job_max_attempts: int = 3
    worker_heartbeat_path: str = "/tmp/worker-heartbeat"  # noqa: S108 (tmpfs in the container)

    # LLM: a free OpenAI-compatible hosted tier first, local Ollama as the fallback.
    llm_primary_url: str = "https://api.groq.com/openai/v1"
    llm_primary_model: str = "openai/gpt-oss-120b"
    llm_primary_key: str = ""
    llm_primary_timeout_seconds: float = 30.0
    # Second hosted model on the same provider: Groq counts quota per model, so this doubles
    # the free daily budget. Leave empty to disable.
    llm_secondary_model: str = "openai/gpt-oss-20b"
    # gpt-oss models think before answering; "low" keeps hidden reasoning tokens small.
    llm_reasoning_effort: str = "low"
    llm_fallback_url: str = "http://host.docker.internal:11434/v1"
    llm_fallback_model: str = "llama3.2:3b"
    local_drafts: bool = True  # lessons by the local model while the hosted quota is used up
    llm_fallback_timeout_seconds: float = 240.0

    # Format generation (week 3).
    generation_concurrency: int = 2  # sections generated at once (free tiers are rate-limited)
    generation_max_wait_seconds: float = 65.0  # wait this long for a rate window, then defer
    # inference-service: embeddings, DIKW tags, NLI. Empty URL or key: lessons without them.
    inference_url: str = ""
    content_inference_api_key: SecretStr = SecretStr("")
    inference_timeout_seconds: float = 60.0  # batches of 32 on a laptop CPU, worker only

    # core-service: whose API keys may call /internal, and the caller's classes, profile, progress.
    core_url: str = "http://core:8000"
    content_core_api_key: SecretStr = SecretStr("")
    api_key_refresh_seconds: float = 60.0
    api_key_max_stale_seconds: float = 900.0

    worker_concurrency: int = 2  # a quiz must not wait behind a long lesson
    worker_metrics_port: int = 0  # Prometheus port of the worker; 0 disables it

    max_courses_per_day: int = 5  # per user; protects the free daily token budget


@lru_cache
def get_settings() -> ContentSettings:
    return ContentSettings()
