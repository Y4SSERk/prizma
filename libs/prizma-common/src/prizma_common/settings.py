"""Base settings shared by every service (env vars only, never hard-coded secrets)."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class PrizmaSettings(BaseSettings):
    """Fields every service needs. Services subclass this and add their own."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    service_name: str = "prizma"
    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    jwt_issuer: str = "prizma-core"
    jwt_audience: str = "prizma"
    jwks_url: str = "http://core:8000/.well-known/jwks.json"
    jwks_cache_ttl_seconds: int = 600
    http_timeout_seconds: float = 2.0
