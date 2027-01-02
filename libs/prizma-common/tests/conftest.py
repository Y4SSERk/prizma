import time
import uuid
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from prizma_common.auth import jwk_thumbprint

ISSUER = "prizma-core"
AUDIENCE = "prizma"


@pytest.fixture(scope="session")
def private_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="session")
def other_private_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="session")
def kid(private_key: rsa.RSAPrivateKey) -> str:
    return jwk_thumbprint(private_key.public_key())


@pytest.fixture
def make_token(private_key: rsa.RSAPrivateKey, kid: str):
    def _make(
        *,
        key: Any = None,
        kid_header: str | None = None,
        exp_delta: int = 900,
        drop: tuple[str, ...] = (),
        **overrides: Any,
    ) -> str:
        now = int(time.time())
        claims: dict[str, Any] = {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": str(uuid.uuid4()),
            "role": "student",
            "iat": now,
            "exp": now + exp_delta,
            "jti": uuid.uuid4().hex,
        }
        claims.update(overrides)
        for name in drop:
            claims.pop(name, None)
        return jwt.encode(
            claims,
            key or private_key,
            algorithm="RS256",
            headers={"kid": kid_header if kid_header is not None else kid},
        )

    return _make
