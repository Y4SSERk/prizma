from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr

from prizma_common.settings import PrizmaSettings


class CoreSettings(PrizmaSettings):
    service_name: str = "core"
    database_url: str = Field(
        default="postgresql+asyncpg://prizma:prizma@localhost:5432/prizma",
        description="SQLAlchemy async URL; always set it through the environment.",
    )
    db_pool_size: int = 5

    jwt_private_key_path: Path = Path("secrets/jwt_private.pem")
    jwt_public_key_path: Path = Path("secrets/jwt_public.pem")
    access_token_ttl_seconds: int = 15 * 60
    refresh_token_ttl_seconds: int = 7 * 24 * 3600

    refresh_cookie_name: str = "prizma_refresh"
    # Behind Caddy the service is mounted at /api/core, so the browser sees /api/core/auth/*.
    refresh_cookie_path: str = "/api/core/auth"
    refresh_cookie_secure: bool = True

    api_key_env: str = "dev"

    # Where the browser opens the app: the class QR code points here.
    public_url: str = "https://localhost:8443"

    # Calls to the other services, with core's own API key (quiz answers, mastery, erasure).
    content_url: str = "http://content:8000"
    inference_url: str = "http://inference:8000"
    core_api_key: SecretStr = SecretStr("")
    history_limit: int = 1000  # answers replayed for knowledge tracing


@lru_cache
def get_settings() -> CoreSettings:
    return CoreSettings()
