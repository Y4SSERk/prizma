import asyncio
import json
import uuid

import httpx
import pytest

from content_service.uploads import Busy, UploadGate


async def test_health(api):
    r = await api.client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "db": "up"}


async def test_upload_requires_auth(api, sample_pdf):
    r = await api.client.post("/courses", files={"file": ("c.pdf", sample_pdf, "application/pdf")})
    assert r.status_code == 401


@pytest.mark.parametrize(
    "token_kw",
    [
        {"exp": 1},  # expired
        {"aud": "someone-else"},
        {"iss": "evil"},
    ],
)
async def test_invalid_tokens_rejected(api, token_kw):
    r = await api.client.get("/courses", headers=api.bearer(api.token(**token_kw)))
    assert r.status_code == 401


async def test_admin_cannot_upload(api, sample_pdf):
    r = await api.upload(api.token("admin"), sample_pdf)
    assert r.status_code == 403


async def test_upload_queues_job_and_routes_default_profile(api, sample_pdf):
    token = api.token("teacher")
    r = await api.upload(token, sample_pdf, filename="../../etc/Bio 101.pdf")
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "queued"

    course = (
        await api.client.get(f"/courses/{body['course_id']}", headers=api.bearer(token))
    ).json()
    assert course["title"] == "Bio 101"  # path parts stripped from the filename
    assert course["top_intelligences"] == ["linguistic", "logical_mathematical", "spatial"]
    assert course["chunk_count"] == 0

    job = (await api.client.get(f"/jobs/{body['job_id']}", headers=api.bearer(token))).json()
    assert job["status"] == "queued" and job["kind"] == "process_course"

    listed = (await api.client.get("/courses", headers=api.bearer(token))).json()
    assert [c["id"] for c in listed] == [body["course_id"]]


async def test_mi_scores_route_top_three(api, sample_pdf):
    token = api.token("student")
    scores = [0.1, 0.2, 0.9, 0.3, 0.8, 0.1, 0.1, 0.7, 0.1]
    r = await api.upload(token, sample_pdf, mi_scores=json.dumps(scores), title="My course")
    course = (
        await api.client.get(f"/courses/{r.json()['course_id']}", headers=api.bearer(token))
    ).json()
    assert course["title"] == "My course"
    assert course["mi_scores"] == scores
    assert course["top_intelligences"] == ["spatial", "musical", "naturalistic"]


@pytest.mark.parametrize("raw", ["[0.5, 0.5]", "not json", '{"a": 1}', json.dumps([2.0] * 9)])
async def test_invalid_mi_scores(api, sample_pdf, raw):
    r = await api.upload(api.token(), sample_pdf, mi_scores=raw)
    assert r.status_code == 422


async def test_wrong_content_type_rejected(api, sample_pdf):
    r = await api.upload(api.token(), sample_pdf, content_type="image/png")
    assert r.status_code == 415


async def test_fake_pdf_rejected_by_magic_bytes(api):
    r = await api.upload(api.token(), b"MZ\x90\x00 an executable pretending to be a pdf")
    assert r.status_code == 415


async def test_empty_file_rejected(api):
    assert (await api.upload(api.token(), b"")).status_code == 415


async def test_oversized_upload_rejected(api, settings):
    data = b"%PDF-1.4\n" + b"0" * (settings.max_upload_bytes + 1)
    r = await api.upload(api.token(), data)
    assert r.status_code == 413


async def test_other_users_get_404_everywhere(api, sample_pdf):
    owner = api.token("teacher")
    body = (await api.upload(owner, sample_pdf)).json()
    intruder = api.bearer(api.token("teacher"))
    cid = body["course_id"]
    for path in (f"/courses/{cid}", f"/courses/{cid}/chunks", f"/courses/{cid}/concepts"):
        assert (await api.client.get(path, headers=intruder)).status_code == 404
    assert (await api.client.get(f"/jobs/{body['job_id']}", headers=intruder)).status_code == 404
    assert (await api.client.get("/courses", headers=intruder)).json() == []


async def test_unknown_ids_404(api):
    headers = api.bearer(api.token())
    assert (await api.client.get(f"/courses/{uuid.uuid4()}", headers=headers)).status_code == 404
    assert (await api.client.get(f"/jobs/{uuid.uuid4()}", headers=headers)).status_code == 404


async def test_daily_upload_quota(api, sample_pdf, settings):
    token = api.token("student")
    for _ in range(settings.max_courses_per_day):
        assert (await api.upload(token, sample_pdf)).status_code == 202
    r = await api.upload(token, sample_pdf)
    assert r.status_code == 429 and r.headers["retry-after"] == "3600"
    # The limit is per user.
    assert (await api.upload(api.token("student"), sample_pdf)).status_code == 202


async def test_lesson_endpoints_are_owner_only(api, sample_pdf):
    body = (await api.upload(api.token("teacher"), sample_pdf)).json()
    intruder = api.bearer(api.token("teacher"))
    cid = body["course_id"]
    for path in (f"/lessons/{cid}", f"/lessons/{cid}/levels/data"):
        assert (await api.client.get(path, headers=intruder)).status_code == 404
    assert (await api.client.get(f"/lessons/{cid}")).status_code == 401


async def test_unknown_level_rejected(api, sample_pdf):
    token = api.token()
    cid = (await api.upload(token, sample_pdf)).json()["course_id"]
    r = await api.client.get(f"/lessons/{cid}/levels/enlightenment", headers=api.bearer(token))
    assert r.status_code == 422


async def test_level_pending_while_course_is_analysed(api, sample_pdf):
    token = api.token()
    body = (await api.upload(token, sample_pdf)).json()
    r = await api.client.get(
        f"/lessons/{body['course_id']}/levels/wisdom", headers=api.bearer(token)
    )
    assert r.status_code == 202
    assert r.json()["status"] == "pending" and r.json()["job_ids"] == []  # nothing queued yet


# --- abuse (OWASP API4: resource consumption) ------------------------------------------------


class Unread(httpx.AsyncByteStream):
    """A body that fails the test when the server starts to receive it."""

    async def __aiter__(self):
        raise AssertionError("the body was read")
        yield b""


@pytest.mark.parametrize(
    ("role", "size", "status"),
    [
        (None, 1000, 401),
        ("admin", 1000, 403),
        ("student", None, 411),
        ("student", -5, 411),
        ("student", 10**12, 413),
    ],
)
async def test_a_file_is_refused_before_it_is_received(api, role, size, status):
    headers = {"content-type": "multipart/form-data; boundary=x"}
    if role:
        headers |= api.bearer(api.token(role))
    if size:
        headers["content-length"] = str(size)
    r = await api.client.post("/courses", headers=headers, content=Unread())
    assert r.status_code == status


async def test_deleting_a_course_does_not_give_an_upload_back(api, sample_pdf, settings):
    token = api.token()
    for _ in range(settings.max_courses_per_day):
        made = (await api.upload(token, sample_pdf)).json()
        gone = await api.client.delete(f"/courses/{made['course_id']}", headers=api.bearer(token))
        assert gone.status_code == 204
    assert (await api.upload(token, sample_pdf)).status_code == 429
    job = (await api.client.get(f"/jobs/{made['job_id']}", headers=api.bearer(token))).json()
    assert job["status"] == "failed"  # and no worker takes it


async def test_an_erased_account_cannot_upload(api, core, sample_pdf):
    owner = str(uuid.uuid4())
    core.erased.add(owner)
    for form in ({}, {"mi_scores": json.dumps([0.5] * 9)}, {"class_id": str(uuid.uuid4())}):
        r = await api.upload(api.token(sub=owner), sample_pdf, **form)
        assert r.status_code == 401, form


@pytest.mark.parametrize(
    "form",
    [
        {"title": "a\x00b"},
        {"mi_scores": "[" * 50_000},
        {"mi_scores": "[Infinity,0,0,0,0,0,0,0,0]"},
        {"mi_scores": "[NaN,0,0,0,0,0,0,0,0]"},
    ],
)
async def test_unusable_text_is_a_422(api, sample_pdf, form):
    assert (await api.upload(api.token(), sample_pdf, **form)).status_code == 422


async def test_uploads_take_turns_when_they_do_not_fit_together():
    gate, order = UploadGate(at_once=100), []
    users = [uuid.uuid4() for _ in range(3)]
    release = asyncio.Event()

    async def send(n: int, size: int) -> None:
        async with gate.room(users[n], size):
            order.append(n)
            await release.wait()

    tasks = [asyncio.create_task(send(n, size)) for n, size in enumerate((80, 90, 10))]
    await asyncio.sleep(0.1)
    assert order == [0]  # the small one waits its turn: a large one is not kept out for ever
    with pytest.raises(Busy):
        async with gate.room(users[0], 1):  # one file at a time for each user
            pass
    release.set()
    await asyncio.gather(*tasks)
    assert order == [0, 1, 2] and gate.taken == 0


async def test_an_upload_does_not_wait_for_ever():
    gate = UploadGate(at_once=100, patience=0.1)
    async with gate.room(uuid.uuid4(), 100):
        with pytest.raises(Busy):
            async with gate.room(uuid.uuid4(), 1):
                pass
    async with gate.room(uuid.uuid4(), 500):  # larger than the gate: alone, but not refused
        assert gate.taken == 500
    assert gate.taken == 0
