"""Prepare Airflow's schema, then run its API server, scheduler and DAG processor together.

Airflow gets its own Postgres role, which owns one schema and cannot read the services' data. The
role's password is new at every start: nothing else ever connects with it.

`python start.py trigger kt` starts the retrain DAG through the running API server.
"""

import json
import os
import secrets
import signal
import subprocess
import sys
import time
import urllib.request

import psycopg2
from psycopg2 import sql

COMPONENTS = (["api-server", "--host", "0.0.0.0"], ["scheduler"], ["dag-processor"])  # noqa: S104


def prepare_role(password: str) -> None:
    env = os.environ
    conn = psycopg2.connect(
        host="postgres",
        user=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        dbname=env["POSTGRES_DB"],
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'airflow'")
        if cur.fetchone() is None:
            cur.execute("CREATE ROLE airflow LOGIN")
        cur.execute(sql.SQL("ALTER ROLE airflow PASSWORD {}").format(sql.Literal(password)))
        cur.execute("ALTER ROLE airflow SET search_path = airflow")
        cur.execute("CREATE SCHEMA IF NOT EXISTS airflow AUTHORIZATION airflow")
    conn.close()


API = "http://127.0.0.1:8080"


def call(path: str, body: dict, token: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(API + path, json.dumps(body).encode(), headers)  # noqa: S310
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        return json.load(response)


def trigger(model: str) -> int:
    """The CLI would need the database password, which only the running processes hold."""
    with urllib.request.urlopen(f"{API}/auth/token", timeout=30) as response:  # noqa: S310
        token = json.load(response)["access_token"]
    run = call(
        "/api/v2/dags/retrain/dagRuns", {"logical_date": None, "conf": {"model": model}}, token
    )
    print(
        f"{run['dag_run_id']} is {run['state']}: follow it in the Airflow page, then make promote"
    )
    return 0


def main() -> int:
    password = secrets.token_urlsafe(32)
    prepare_role(password)
    env = os.environ.copy()
    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD"):  # the DAG tasks have no use for them
        env.pop(name)
    at = f"airflow:{password}@postgres:5432/{env['POSTGRES_DB']}"
    env["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"] = f"postgresql+psycopg2://{at}"
    env["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC"] = f"postgresql+asyncpg://{at}"
    # Shared by the three processes, never written down.
    env.setdefault("AIRFLOW__API_AUTH__JWT_SECRET", secrets.token_urlsafe(48))
    env.setdefault("AIRFLOW__API__SECRET_KEY", secrets.token_urlsafe(32))
    subprocess.run(["airflow", "db", "migrate"], env=env, check=True)  # noqa: S607

    running = [subprocess.Popen(["airflow", *c], env=env) for c in COMPONENTS]  # noqa: S603, S607

    def stop(*_: object) -> None:
        for process in running:
            process.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    # One dead component would leave a half-working Airflow: stop all, Docker restarts them.
    while all(process.poll() is None for process in running):
        time.sleep(2)
    stop()
    return max(abs(process.wait(timeout=60)) for process in running)


if __name__ == "__main__":
    sys.exit(trigger(sys.argv[2]) if sys.argv[1:2] == ["trigger"] else main())
