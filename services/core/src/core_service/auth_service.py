"""Refresh-token lifecycle: issue, rotate (with reuse detection), revoke a family."""

import logging
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.models import RefreshToken, User
from core_service.security import new_refresh_token, sha256_hex

log = logging.getLogger(__name__)


class RefreshError(Exception):
    """Missing, unknown, expired or reused refresh token."""


def _now() -> datetime:
    return datetime.now(UTC)


async def issue_refresh_token(
    session: AsyncSession, user_id: uuid.UUID, ttl_seconds: int, family_id: uuid.UUID | None = None
) -> tuple[str, RefreshToken]:
    raw = new_refresh_token()
    row = RefreshToken(
        id=uuid.uuid4(),
        user_id=user_id,
        token_hash=sha256_hex(raw),
        family_id=family_id or uuid.uuid4(),
        expires_at=_now() + timedelta(seconds=ttl_seconds),
    )
    session.add(row)
    return raw, row


async def revoke_family(session: AsyncSession, family_id: uuid.UUID) -> None:
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=_now())
    )


async def rotate_refresh_token(
    session: AsyncSession, raw: str, ttl_seconds: int
) -> tuple[User, str]:
    """Swap a valid refresh token for a new one in the same family.

    Presenting a token that was already rotated or revoked means it leaked: the whole family is
    revoked (committed before raising) so the attacker's and the victim's sessions both end.
    """
    token = await session.scalar(
        select(RefreshToken).where(RefreshToken.token_hash == sha256_hex(raw)).with_for_update()
    )
    if token is None:
        raise RefreshError("unknown refresh token")
    if token.revoked_at is not None:
        log.warning(
            "refresh token reuse detected",
            extra={"family_id": str(token.family_id), "user_id": str(token.user_id)},
        )
        await revoke_family(session, token.family_id)
        await session.commit()
        raise RefreshError("refresh token reused")
    if token.expires_at <= _now():
        raise RefreshError("refresh token expired")
    user = await session.get(User, token.user_id)
    if user is None or not user.is_active:
        raise RefreshError("user inactive")

    new_raw, new_row = await issue_refresh_token(session, user.id, ttl_seconds, token.family_id)
    token.revoked_at = _now()
    token.replaced_by_id = new_row.id
    await session.commit()
    return user, new_raw


async def revoke_by_raw_token(session: AsyncSession, raw: str) -> None:
    token = await session.scalar(
        select(RefreshToken).where(RefreshToken.token_hash == sha256_hex(raw))
    )
    if token is not None:
        await revoke_family(session, token.family_id)
        await session.commit()
