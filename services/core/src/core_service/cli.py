"""Admin CLI.

- `python -m core_service.cli create-admin --email admin@example.com`: the password is read
  from ADMIN_PASSWORD or prompted for; it is never a CLI argument.
- `python -m core_service.cli create-api-key --name content-worker --scope predict:read`:
  prints the new key once on stdout. Any older key with that name is revoked.
- `python -m core_service.cli seed-api-keys`: registers the keys in API_KEYS_SEED, a JSON list of
  {"name", "scopes", "key"}. Kubernetes uses it: Terraform creates the keys, core stores hashes.
- `python -m core_service.cli export-mi`: the MI answers as anonymous CSV, for Cronbach's alpha.
"""

import argparse
import asyncio
import csv
import getpass
import json
import os
import sys
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.config import get_settings
from core_service.db import make_engine, make_sessionmaker
from core_service.learning import MI_TEST
from core_service.models import ApiKey, ApiKeyScope, MIProfile, Role, User
from core_service.security import hash_password, new_api_key, sha256_hex


async def create_admin(email: str, password: str) -> str:
    engine = make_engine(get_settings().database_url, pool_size=1)
    try:
        async with make_sessionmaker(engine)() as session:
            existing = await session.scalar(select(User).where(User.email == email))
            if existing is not None:
                existing.role = Role.ADMIN
                existing.password_hash = hash_password(password)
                await session.commit()
                return f"updated {email} to admin"
            session.add(User(email=email, password_hash=hash_password(password), role=Role.ADMIN))
            await session.commit()
            return f"created admin {email}"
    finally:
        await engine.dispose()


async def rotate_api_key(
    session: AsyncSession, name: str, scopes: list[str], days: int, env: str
) -> str:
    """Create a key and revoke the older ones with the same name; returns the raw key."""
    now = datetime.now(UTC)
    await session.execute(
        update(ApiKey)
        .where(ApiKey.name == name, ApiKey.revoked_at.is_(None))
        .values(revoked_at=now)
    )
    raw = new_api_key(env)
    session.add(
        ApiKey(
            name=name,
            key_hash=sha256_hex(raw),
            prefix=raw[: len(f"pk_{env}_") + 6],
            scopes=sorted(set(scopes)),
            expires_at=now + timedelta(days=days),
        )
    )
    await session.commit()
    return raw


async def create_api_key(name: str, scopes: list[str], days: int) -> str:
    settings = get_settings()
    engine = make_engine(settings.database_url, pool_size=1)
    try:
        async with make_sessionmaker(engine)() as session:
            return await rotate_api_key(session, name, scopes, days, settings.api_key_env)
    finally:
        await engine.dispose()


async def seed_api_keys(session: AsyncSession, seed: list[dict], days: int = 365) -> int:
    """Store the hash of each given key; safe to run at every start."""
    now = datetime.now(UTC)
    added = 0
    for entry in seed:
        name, raw = str(entry["name"]), str(entry["key"])
        scopes = sorted({ApiKeyScope(s).value for s in entry["scopes"]})
        if len(raw) < 32:
            raise ValueError(f"key {name!r} is too short")
        row = await session.scalar(select(ApiKey).where(ApiKey.key_hash == sha256_hex(raw)))
        if row is None:
            await session.execute(
                update(ApiKey)
                .where(ApiKey.name == name, ApiKey.revoked_at.is_(None))
                .values(revoked_at=now)
            )
            row = ApiKey(name=name, key_hash=sha256_hex(raw), prefix=raw[:12])
            session.add(row)
            added += 1
        row.scopes, row.expires_at = scopes, now + timedelta(days=days)
    await session.commit()
    return added


async def run_seed() -> int:
    engine = make_engine(get_settings().database_url, pool_size=1)
    try:
        async with make_sessionmaker(engine)() as session:
            return await seed_api_keys(session, json.loads(os.environ["API_KEYS_SEED"]))
    finally:
        await engine.dispose()


async def export_mi(out) -> None:
    """Answers only: no ids, no e-mails, no dates."""
    engine = make_engine(get_settings().database_url, pool_size=1)
    try:
        async with make_sessionmaker(engine)() as session:
            rows = list(await session.scalars(select(MIProfile.answers)))
    finally:
        await engine.dispose()
    items = [i["id"] for i in MI_TEST["items"]]
    writer = csv.DictWriter(out, items, lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda a: [a[i] for i in items]))  # hides sign-up order


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="core_service.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create-admin")
    create.add_argument("--email", required=True)
    key = sub.add_parser("create-api-key")
    key.add_argument("--name", required=True)
    key.add_argument(
        "--scope", action="append", required=True, choices=[s.value for s in ApiKeyScope]
    )
    key.add_argument("--days", type=int, default=90, choices=range(1, 366), metavar="1-365")
    sub.add_parser("seed-api-keys")
    sub.add_parser("export-mi")
    args = parser.parse_args(argv)

    if args.command == "seed-api-keys":
        print(f"{asyncio.run(run_seed())} API keys added")
        return 0
    if args.command == "export-mi":
        asyncio.run(export_mi(sys.stdout))
        return 0

    if args.command == "create-api-key":
        print(asyncio.run(create_api_key(args.name, args.scope, args.days)))
        return 0

    password = os.environ.get("ADMIN_PASSWORD") or getpass.getpass("Admin password: ")
    if len(password) < 10:
        print("password must be at least 10 characters", file=sys.stderr)
        return 2
    print(asyncio.run(create_admin(args.email.strip().lower(), password)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
