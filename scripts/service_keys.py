"""Create the services' API keys and store them in .env. The keys are never printed.

Runs the core CLI inside the running stack; the previous key of the same name is revoked.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"
COMPOSE_FILE = "infra/compose/docker-compose.yml"
COMPOSE = ["docker", "compose", "-f", COMPOSE_FILE, "--env-file", ".env", "--profile", "app"]
# .env variable -> (key name, scope)
KEYS = {
    "INFERENCE_CORE_API_KEY": ("inference-service", "keys:read"),
    "CONTENT_INFERENCE_API_KEY": ("content-worker", "predict:read"),
}


def set_var(text: str, name: str, value: str) -> str:
    line = f"{name}={value}"
    pattern = re.compile(rf"^{name}=.*$", re.MULTILINE)
    if pattern.search(text):
        return pattern.sub(lambda _: line, text)
    return f"{text.rstrip()}\n{line}\n"


def create(name: str, scope: str, days: int = 90) -> str:
    cli = ["python", "-m", "core_service.cli", "create-api-key", "--name", name]
    cli += ["--scope", scope, "--days", str(days)]
    out = subprocess.run(  # noqa: S603
        [*COMPOSE, "exec", "-T", "core", *cli],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    key = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    if out.returncode != 0 or not re.fullmatch(r"[A-Za-z0-9_\-.]{20,}", key):
        raise SystemExit(f"could not create the key {name!r}: {out.stderr.strip()[-300:]}")
    return key


def main() -> int:
    for variable, (name, scope) in KEYS.items():
        key = create(name, scope)
        # Saved one by one: a created key is never lost if the next one fails.
        text = set_var(ENV.read_text(encoding="utf-8"), variable, key)
        ENV.write_text(text, encoding="utf-8", newline="\n")
        print(f"{variable}: saved to .env ({scope}, 90 days)")
    print("Restart to apply: make up")
    return 0


if __name__ == "__main__":
    sys.exit(main())
