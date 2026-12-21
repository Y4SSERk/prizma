from functools import lru_cache

from pydantic import Field

from prizma_common.settings import PrizmaSettings


class ContentSettings(PrizmaSettings):
    service_name: str = "content"
    database_url: str = Field(
        default="postgresql+asyncpg://prizma:prizma@localhost:5432/prizma",
        description="SQLAlchemy async URL; always set it through the environment.",
    )
    db_pool_size: int = 5

    # Upload limits (spec F05 / section 5).
    max_upload_bytes: int = 20 * 1024 * 1024
    max_pages: int = 80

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
    llm_fallback_url: str = "http://host.docker.internal:11434/v1"
    llm_fallback_model: str = "llama3.2:3b"
    llm_fallback_timeout_seconds: float = 240.0


@lru_cache
def get_settings() -> ContentSettings:
    return ContentSettings()
