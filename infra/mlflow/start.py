"""Create MLflow's own Postgres schema, then become the MLflow server (one worker)."""

import os
import sys
from urllib.parse import quote

import psycopg2


def main() -> None:
    env = os.environ
    conn = psycopg2.connect(
        host="postgres",
        user=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        dbname=env["POSTGRES_DB"],
    )
    with conn, conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS mlflow")
    conn.close()
    user, password = quote(env["POSTGRES_USER"], safe=""), quote(env["POSTGRES_PASSWORD"], safe="")
    # Through the environment, not argv: the password must not show up in `ps`.
    env["MLFLOW_BACKEND_STORE_URI"] = (
        f"postgresql+psycopg2://{user}:{password}@postgres:5432/{env['POSTGRES_DB']}"
        "?options=-csearch_path%3Dmlflow"
    )
    args = [
        "server",
        "--host=0.0.0.0",
        "--port=5000",
        "--workers=1",
        "--serve-artifacts",
        "--artifacts-destination=/mlartifacts",
        "--allowed-hosts=mlflow:5000,localhost:*,127.0.0.1:*",
    ]
    os.execv(sys.executable, [sys.executable, "-m", "mlflow", *args])  # noqa: S606


if __name__ == "__main__":
    main()
