import json
import uuid

import pytest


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


async def test_level_pending_while_course_is_analysed(api, sample_pdf, core):
    core.unlocked.add("wisdom")
    token = api.token()
    body = (await api.upload(token, sample_pdf)).json()
    r = await api.client.get(
        f"/lessons/{body['course_id']}/levels/wisdom", headers=api.bearer(token)
    )
    assert r.status_code == 202
    assert r.json()["status"] == "pending" and r.json()["job_id"] is None  # nothing queued yet
