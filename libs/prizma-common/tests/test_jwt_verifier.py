import httpx
import jwt
import pytest

from prizma_common.auth import (
    JWKSKeyProvider,
    JWTVerifier,
    StaticKeyProvider,
    TokenError,
    public_jwk,
)

ISSUER = "prizma-core"
AUDIENCE = "prizma"


@pytest.fixture
def verifier(private_key, kid) -> JWTVerifier:
    return JWTVerifier(StaticKeyProvider({kid: private_key.public_key()}), ISSUER, AUDIENCE)


async def test_valid_token(verifier, make_token):
    principal = await verifier.verify(make_token(role="teacher", sub="u-1"))
    assert principal.sub == "u-1"
    assert principal.role == "teacher"


async def test_expired_token_rejected(verifier, make_token):
    with pytest.raises(TokenError):
        await verifier.verify(make_token(exp_delta=-1))


async def test_wrong_audience_rejected(verifier, make_token):
    with pytest.raises(TokenError):
        await verifier.verify(make_token(aud="someone-else"))


async def test_wrong_issuer_rejected(verifier, make_token):
    with pytest.raises(TokenError):
        await verifier.verify(make_token(iss="evil"))


@pytest.mark.parametrize("claim", ["sub", "role", "jti", "exp", "iat", "aud", "iss"])
async def test_missing_required_claim_rejected(verifier, make_token, claim):
    with pytest.raises(TokenError):
        await verifier.verify(make_token(drop=(claim,)))


async def test_bad_signature_rejected(verifier, make_token, other_private_key):
    # Signed by another key but claiming our kid.
    with pytest.raises(TokenError):
        await verifier.verify(make_token(key=other_private_key))


async def test_unknown_kid_rejected(verifier, make_token):
    with pytest.raises(TokenError):
        await verifier.verify(make_token(kid_header="nope"))


async def test_hs256_and_none_rejected(verifier, kid):
    hs = jwt.encode({"sub": "x"}, "secret", algorithm="HS256", headers={"kid": kid})
    none = jwt.encode({"sub": "x"}, None, algorithm="none", headers={"kid": kid})
    for token in (hs, none, "not-a-jwt"):
        with pytest.raises(TokenError):
            await verifier.verify(token)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def jwks_client(keys_by_call: list[list[dict]], calls: list[int]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        index = min(len(calls), len(keys_by_call) - 1)
        calls.append(1)
        return httpx.Response(200, json={"keys": keys_by_call[index]})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_jwks_keys_cached_for_ttl(private_key, kid, make_token):
    calls: list[int] = []
    clock = Clock()
    jwk = public_jwk(private_key.public_key(), kid)
    async with jwks_client([[jwk]], calls) as client:
        provider = JWKSKeyProvider("http://core/jwks", client, ttl_seconds=600, clock=clock)
        verifier = JWTVerifier(provider, ISSUER, AUDIENCE)
        await verifier.verify(make_token())
        clock.now += 599
        await verifier.verify(make_token())
        assert len(calls) == 1
        clock.now += 2  # past the 10-min TTL
        await verifier.verify(make_token())
        assert len(calls) == 2


async def test_jwks_unknown_kid_refetches_once_then_rate_limited(
    private_key, other_private_key, kid, make_token
):
    from prizma_common.auth import jwk_thumbprint

    calls: list[int] = []
    clock = Clock()
    new_kid = jwk_thumbprint(other_private_key.public_key())
    old = public_jwk(private_key.public_key(), kid)
    new = public_jwk(other_private_key.public_key(), new_kid)
    async with jwks_client([[old], [old, new]], calls) as client:
        provider = JWKSKeyProvider("http://core/jwks", client, min_refetch_seconds=30, clock=clock)
        verifier = JWTVerifier(provider, ISSUER, AUDIENCE)
        await verifier.verify(make_token())
        clock.now += 31
        # Key rotation: a token with the new kid triggers one early refetch.
        await verifier.verify(make_token(key=other_private_key, kid_header=new_kid))
        assert len(calls) == 2
        # Garbage kids right after do not trigger more fetches.
        for _ in range(5):
            with pytest.raises(TokenError):
                await verifier.verify(make_token(kid_header="forged"))
        assert len(calls) == 2


async def test_jwks_unavailable_on_first_fetch_is_token_error(make_token):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verifier = JWTVerifier(JWKSKeyProvider("http://core/jwks", client), ISSUER, AUDIENCE)
        with pytest.raises(TokenError):
            await verifier.verify(make_token())
