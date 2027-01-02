"""Uploaded files are stored in pieces: one value of 50 MB took the database down."""

import uuid
from hashlib import sha256
from io import BytesIO

import pytest
from fastapi import UploadFile
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError

from content_service import files
from content_service.db import make_engine
from content_service.models import Course, CourseFile, FilePart

from .conftest import TEST_DATABASE_URL


async def _course(session) -> uuid.UUID:
    course = Course(
        id=uuid.uuid4(),
        owner_id=uuid.uuid4(),
        title="t",
        status="queued",
        mi_scores=[0.5] * 9,
        top_intelligences=["linguistic"],
        groups=[],
    )
    session.add(course)
    await session.flush()
    return course.id


@pytest.mark.parametrize("size", [1, 99, 100, 101, 1234])
async def test_a_file_comes_back_whole(session, monkeypatch, size):
    monkeypatch.setattr(files, "PART_BYTES", 100)
    data = bytes(i % 251 for i in range(size))
    course_id = await _course(session)
    upload = UploadFile(BytesIO(data), size=size)
    await upload.read(50)  # the first bytes were looked at before
    await files.save(session, course_id, "a.pdf", upload)
    assert await files.load(session, course_id) == data
    largest, parts = (
        await session.execute(select(func.max(func.length(FilePart.data)), func.count()))
    ).one()
    assert largest <= 100 and parts == -(-size // 100)
    kept = await session.get(CourseFile, course_id)
    assert (kept.size_bytes, kept.sha256) == (size, sha256(data).hexdigest())
    await session.delete(kept)
    await session.flush()
    assert await files.load(session, course_id) is None  # the pieces go with it


async def test_a_database_error_does_not_quote_the_data(session):
    engine = make_engine(TEST_DATABASE_URL, pool_size=1)
    with pytest.raises(DBAPIError) as caught:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT CAST(:v AS integer)"), {"v": "the secret lesson"})
    await engine.dispose()
    assert "[SQL: " in str(caught.value)
    assert "parameters hidden" in str(caught.value)
