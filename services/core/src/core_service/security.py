"""Password hashing (argon2id), RS256 access tokens, opaque refresh tokens and API keys."""

import asyncio
import hashlib
import secrets
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key, load_pem_public_key

from prizma_common.auth import ALGORITHM, jwk_thumbprint, public_jwk

# argon2id with the OWASP minimum profile (m=19 MiB, t=2, p=1). argon2-cffi's default (64 MiB)
# would let two concurrent logins push core-service past its 160 MB container limit.
# Parameters are stored in each hash, so changing them later still verifies old hashes.
_hasher = PasswordHasher(time_cost=2, memory_cost=19 * 1024, parallelism=1)
# Verified when the email is unknown, so both login failures cost the same time.
_DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(16))


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    try:
        return _hasher.verify(password_hash or _DUMMY_HASH, password) and password_hash is not None
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


# Argon2 is slow on purpose: off the event loop, or a burst of sign-ups stops every other request.
# Two at a time bounds its memory (19 MiB each) as well as its CPU.
_hashing = ThreadPoolExecutor(max_workers=2, thread_name_prefix="argon2")


async def hash_password_async(password: str) -> str:
    return await asyncio.get_running_loop().run_in_executor(_hashing, hash_password, password)


async def verify_password_async(password_hash: str | None, password: str) -> bool:
    return await asyncio.get_running_loop().run_in_executor(
        _hashing, verify_password, password_hash, password
    )


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def new_refresh_token() -> str:
    return secrets.token_urlsafe(32)


def new_api_key(env: str) -> str:
    return f"pk_{env}_{secrets.token_urlsafe(32)}"


@dataclass(frozen=True)
class SigningKeys:
    private_key: RSAPrivateKey
    public_key: RSAPublicKey
    kid: str

    @classmethod
    def load(cls, private_path: Path, public_path: Path) -> "SigningKeys":
        private_key = load_pem_private_key(private_path.read_bytes(), password=None)
        public_key = load_pem_public_key(public_path.read_bytes())
        if not isinstance(private_key, RSAPrivateKey) or not isinstance(public_key, RSAPublicKey):
            raise ValueError("JWT keys must be RSA")
        if private_key.public_key().public_numbers() != public_key.public_numbers():
            raise ValueError("JWT public key does not match the private key")
        return cls(private_key, public_key, jwk_thumbprint(public_key))

    def jwks(self) -> dict[str, list[dict[str, str]]]:
        return {"keys": [public_jwk(self.public_key, self.kid)]}


class TokenIssuer:
    def __init__(self, keys: SigningKeys, issuer: str, audience: str, ttl_seconds: int) -> None:
        self.keys = keys
        self.issuer = issuer
        self.audience = audience
        self.ttl_seconds = ttl_seconds

    def issue_access_token(self, user_id: uuid.UUID, role: str) -> str:
        now = int(time.time())
        claims: dict[str, Any] = {
            "iss": self.issuer,
            "aud": self.audience,
            "sub": str(user_id),
            "role": role,
            "iat": now,
            "exp": now + self.ttl_seconds,
            "jti": uuid.uuid4().hex,
        }
        return jwt.encode(
            claims, self.keys.private_key, algorithm=ALGORITHM, headers={"kid": self.keys.kid}
        )
