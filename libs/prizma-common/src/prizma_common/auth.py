"""JWT (RS256) verification against the core JWKS endpoint, plus FastAPI role dependencies.

Every service verifies access tokens locally: no auth call per request. Keys are fetched from
``/.well-known/jwks.json`` and cached (10 min by default); an unknown ``kid`` triggers one early
refetch, rate-limited so forged ``kid`` values cannot hammer core.
"""

import asyncio
import base64
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol

import httpx
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt.algorithms import RSAAlgorithm

ALGORITHM = "RS256"
REQUIRED_CLAIMS = ["iss", "aud", "sub", "role", "iat", "exp", "jti"]


class TokenError(Exception):
    """The token is malformed, expired, signed with an unknown key or has wrong claims."""


@dataclass(frozen=True, slots=True)
class Principal:
    sub: str
    role: str
    jti: str
    claims: dict[str, Any] = field(repr=False)


def jwk_thumbprint(public_key: Any) -> str:
    """RFC 7638 SHA-256 thumbprint of an RSA public key, used as the ``kid``."""
    jwk = RSAAlgorithm.to_jwk(public_key, as_dict=True)
    canonical = json.dumps(
        {"e": jwk["e"], "kty": "RSA", "n": jwk["n"]}, sort_keys=True, separators=(",", ":")
    )
    return (
        base64.urlsafe_b64encode(hashlib.sha256(canonical.encode()).digest()).rstrip(b"=").decode()
    )


def public_jwk(public_key: Any, kid: str) -> dict[str, str]:
    jwk = RSAAlgorithm.to_jwk(public_key, as_dict=True)
    return {"kty": "RSA", "use": "sig", "alg": ALGORITHM, "kid": kid, "n": jwk["n"], "e": jwk["e"]}


class KeyProvider(Protocol):
    async def get_key(self, kid: str) -> Any: ...


class StaticKeyProvider:
    """Keys known in-process (core-service verifies its own tokens with its public key)."""

    def __init__(self, keys: dict[str, Any]) -> None:
        self._keys = keys

    async def get_key(self, kid: str) -> Any:
        try:
            return self._keys[kid]
        except KeyError:
            raise TokenError("unknown signing key") from None


class JWKSKeyProvider:
    """Fetches and caches the JWKS document from core-service."""

    def __init__(
        self,
        url: str,
        client: httpx.AsyncClient,
        ttl_seconds: float = 600,
        min_refetch_seconds: float = 30,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._url = url
        self._client = client
        self._ttl = ttl_seconds
        self._min_refetch = min_refetch_seconds
        self._clock = clock
        self._keys: dict[str, Any] = {}
        self._fetched_at: float | None = None
        self._lock = asyncio.Lock()

    def _age(self) -> float:
        return float("inf") if self._fetched_at is None else self._clock() - self._fetched_at

    async def _refresh(self) -> None:
        try:
            resp = await self._client.get(self._url)
            resp.raise_for_status()
            keys = {}
            for jwk in resp.json().get("keys", []):
                if jwk.get("kty") == "RSA" and jwk.get("alg", ALGORITHM) == ALGORITHM:
                    keys[jwk["kid"]] = RSAAlgorithm.from_jwk(jwk)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            if not self._keys:
                raise TokenError("signing keys unavailable") from exc
            return  # keep serving the last good key set
        self._keys = keys
        self._fetched_at = self._clock()

    async def get_key(self, kid: str) -> Any:
        async with self._lock:
            if self._age() >= self._ttl or (
                kid not in self._keys and self._age() >= self._min_refetch
            ):
                await self._refresh()
        try:
            return self._keys[kid]
        except KeyError:
            raise TokenError("unknown signing key") from None


class JWTVerifier:
    def __init__(self, keys: KeyProvider, issuer: str, audience: str, leeway: int = 0) -> None:
        self._keys = keys
        self._issuer = issuer
        self._audience = audience
        self._leeway = leeway

    async def verify(self, token: str) -> Principal:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError as exc:
            raise TokenError("malformed token") from exc
        if header.get("alg") != ALGORITHM:
            raise TokenError("unexpected algorithm")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise TokenError("missing kid")
        key = await self._keys.get_key(kid)
        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=[ALGORITHM],
                audience=self._audience,
                issuer=self._issuer,
                leeway=self._leeway,
                options={"require": REQUIRED_CLAIMS},
            )
        except jwt.InvalidTokenError as exc:
            raise TokenError(str(exc)) from exc
        return Principal(
            sub=str(claims["sub"]), role=str(claims["role"]), jti=claims["jti"], claims=claims
        )


# --- FastAPI dependencies -------------------------------------------------------------------

_bearer = HTTPBearer(auto_error=False)


def _unauthorized(detail: str = "Not authenticated") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_verifier(request: Request) -> JWTVerifier:
    """Services put their verifier on ``app.state.jwt_verifier`` at startup."""
    return request.app.state.jwt_verifier


async def get_current_principal(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    verifier: Annotated[JWTVerifier, Depends(get_verifier)],
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()
    try:
        return await verifier.verify(credentials.credentials)
    except TokenError:
        raise _unauthorized("Invalid or expired token") from None


CurrentPrincipal = Annotated[Principal, Depends(get_current_principal)]


async def authenticate(request: Request) -> Principal:
    """The same check outside a dependency: before the body of the request is read."""
    return await get_current_principal(await _bearer(request), get_verifier(request))


def require_role(*roles: str) -> Callable[..., Awaitable[Principal]]:
    """Dependency factory: ``Depends(require_role("teacher", "admin"))``."""
    if not roles:
        raise ValueError("require_role needs at least one role")
    allowed = frozenset(roles)

    async def dependency(principal: CurrentPrincipal) -> Principal:
        if principal.role not in allowed:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient role")
        return principal

    return dependency
