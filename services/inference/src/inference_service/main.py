from fastapi import FastAPI

from prizma_common.logging import configure_logging
from prizma_common.metrics import instrument_app
from prizma_common.settings import PrizmaSettings


class Settings(PrizmaSettings):
    service_name: str = "inference"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.service_name, settings.log_level)
    app = FastAPI(title="Prizma inference-service", version="0.1.0")
    instrument_app(app, settings.service_name)

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
