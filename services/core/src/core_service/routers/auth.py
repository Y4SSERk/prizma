from math import ceil

from fastapi import APIRouter, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from core_service.auth_service import (
    RefreshError,
    issue_refresh_token,
    revoke_by_raw_token,
    rotate_refresh_token,
)
from core_service.config import CoreSettings
from core_service.db import SessionDep
from core_service.deps import CurrentUser, IssuerDep, SettingsDep
from core_service.login_limit import LoginLimit
from core_service.models import User
from core_service.schemas import LoginIn, RegisterIn, TokenOut, UserOut
from core_service.security import hash_password_async, verify_password_async

router = APIRouter(prefix="/auth", tags=["auth"])


def _set_refresh_cookie(response: Response, settings: CoreSettings, raw: str) -> None:
    response.set_cookie(
        key=settings.refresh_cookie_name,
        value=raw,
        max_age=settings.refresh_token_ttl_seconds,
        path=settings.refresh_cookie_path,
        secure=settings.refresh_cookie_secure,
        httponly=True,
        samesite="strict",
    )


def clear_refresh_cookie(response: Response, settings: CoreSettings) -> None:
    response.delete_cookie(
        key=settings.refresh_cookie_name,
        path=settings.refresh_cookie_path,
        secure=settings.refresh_cookie_secure,
        httponly=True,
        samesite="strict",
    )


def _refresh_cookie(request: Request) -> str | None:
    return request.cookies.get(request.app.state.settings.refresh_cookie_name)


@router.post("/register", status_code=status.HTTP_201_CREATED, response_model=UserOut)
async def register(body: RegisterIn, session: SessionDep) -> User:
    password_hash = await hash_password_async(body.password)
    user = User(email=body.email, password_hash=password_hash, role=body.role)
    session.add(user)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered") from None
    await session.refresh(user)
    return user


@router.post("/login", response_model=TokenOut)
async def login(
    body: LoginIn,
    request: Request,
    response: Response,
    session: SessionDep,
    settings: SettingsDep,
    issuer: IssuerDep,
) -> TokenOut:
    limit: LoginLimit = request.app.state.login_limit
    # The same for an address nobody registered: the answer does not say who has an account.
    if wait := limit.take(body.email):
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many wrong passwords for this account. Wait a minute, then try again.",
            headers={"Retry-After": str(ceil(wait))},
        )
    user = await session.scalar(select(User).where(User.email == body.email))
    ok = await verify_password_async(user.password_hash if user else None, body.password)
    if user is None or not ok or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    limit.give_back(body.email)
    raw, _ = await issue_refresh_token(session, user.id, settings.refresh_token_ttl_seconds)
    await session.commit()
    _set_refresh_cookie(response, settings, raw)
    return TokenOut(
        access_token=issuer.issue_access_token(user.id, user.role),
        expires_in=settings.access_token_ttl_seconds,
    )


@router.post("/refresh", response_model=TokenOut)
async def refresh(
    request: Request,
    response: Response,
    session: SessionDep,
    settings: SettingsDep,
    issuer: IssuerDep,
) -> TokenOut:
    raw = _refresh_cookie(request)
    if not raw:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing refresh token")
    try:
        user, new_raw = await rotate_refresh_token(session, raw, settings.refresh_token_ttl_seconds)
    except RefreshError:
        # Starlette drops `response` when we raise, so attach the cookie-clearing header here.
        clear = Response()
        clear_refresh_cookie(clear, settings)
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid refresh token",
            headers={"set-cookie": clear.headers["set-cookie"]},
        ) from None
    _set_refresh_cookie(response, settings, new_raw)
    return TokenOut(
        access_token=issuer.issue_access_token(user.id, user.role),
        expires_in=settings.access_token_ttl_seconds,
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(request: Request, session: SessionDep, settings: SettingsDep) -> Response:
    raw = _refresh_cookie(request)
    if raw:
        await revoke_by_raw_token(session, raw)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    clear_refresh_cookie(response, settings)
    return response


@router.get("/me", response_model=UserOut)
async def me(user: CurrentUser) -> User:
    return user
