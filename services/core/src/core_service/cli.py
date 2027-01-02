"""Admin CLI. `python -m core_service.cli create-admin --email admin@example.com`.

The password is read from ADMIN_PASSWORD or prompted for; it is never a CLI argument.
"""

import argparse
import asyncio
import getpass
import os
import sys

from sqlalchemy import select

from core_service.config import get_settings
from core_service.db import make_engine, make_sessionmaker
from core_service.models import Role, User
from core_service.security import hash_password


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="core_service.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create-admin")
    create.add_argument("--email", required=True)
    args = parser.parse_args(argv)

    password = os.environ.get("ADMIN_PASSWORD") or getpass.getpass("Admin password: ")
    if len(password) < 10:
        print("password must be at least 10 characters", file=sys.stderr)
        return 2
    print(asyncio.run(create_admin(args.email.strip().lower(), password)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
