"""Run Alembic migrations to head: `python -m content_service.migrate` (container start-up)."""

from alembic import command
from alembic.config import Config

from content_service.config import get_settings


def alembic_config(database_url: str) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", "content_service:migrations")
    cfg.attributes["database_url"] = database_url
    return cfg


def upgrade(database_url: str, revision: str = "head") -> None:
    command.upgrade(alembic_config(database_url), revision)


if __name__ == "__main__":
    upgrade(get_settings().database_url)
