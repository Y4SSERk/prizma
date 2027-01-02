"""Five wrong passwords a minute for each account, whatever the address they come from."""

from core_service import login_limit
from core_service.login_limit import LoginLimit

WRONG = "not-the-password"


async def _statuses(api, email: str, *passwords: str) -> list[int]:
    return [(await api.login(email, p)).status_code for p in passwords]


async def test_the_sixth_wrong_password_is_refused(api):
    email = (await api.register())["email"]
    assert await _statuses(api, email, *[WRONG] * 5) == [401] * 5
    refused = await api.login(email, WRONG)
    assert refused.status_code == 429
    assert 0 < int(refused.headers["retry-after"]) <= 60
    # Nor does the right one get in, or guessing would only need patience with the answers.
    assert (await api.login(email)).status_code == 429
    assert (await api.login(email.upper())).status_code == 429  # the same account


async def test_a_class_signs_in_from_one_address(api):
    emails = [(await api.register())["email"] for _ in range(12)]
    await _statuses(api, emails[0], *[WRONG] * 6)  # one of them is locked out
    assert [(await api.login(e)).status_code for e in emails[1:]] == [200] * 11


async def test_right_passwords_do_not_count(api):
    email = (await api.register())["email"]
    for _ in range(8):
        assert (await api.login(email)).status_code == 200
    assert await _statuses(api, email, *[WRONG] * 4) == [401] * 4
    assert (await api.login(email)).status_code == 200


async def test_an_unknown_account_gets_the_same_answers(api):
    known = (await api.register())["email"]
    seen = [
        [(r.status_code, r.json()) for r in [await api.login(e, WRONG) for _ in range(6)]]
        for e in (known, "nobody@example.com")
    ]
    assert seen[0] == seen[1]


def test_attempts_at_once_are_all_counted_before_any_is_checked():
    limit = LoginLimit()
    assert [limit.take("a") == 0 for _ in range(8)] == [True] * 5 + [False] * 3


def test_places_come_back_after_a_minute():
    now = [0.0]
    limit = LoginLimit(lambda: now[0])
    for now[0] in (0, 10, 20, 30, 40):
        assert limit.take("a") == 0
    now[0] = 45
    assert limit.take("a") == 15  # until the first one is a minute old
    now[0] = 60
    assert limit.take("a") == 0
    assert limit.take("a") > 0


def test_old_accounts_are_forgotten(monkeypatch):
    monkeypatch.setattr(login_limit, "SWEEP_AT", 3)
    now = [0.0]
    limit = LoginLimit(lambda: now[0])
    for name in "abc":
        limit.take(name)
    limit.give_back("c")
    now[0] = 61
    limit.take("d")
    limit.take("e")
    assert len(limit._tries) <= 3
