"""The uploaded PDF in Postgres, in pieces of 1 MB.

As one value, a 50 MB file took the database past its 256 MB of memory: the kernel killed it, and
every service with it. In pieces, neither side ever holds more of a file than it needs.
"""

import uuid
from hashlib import sha256

from fastapi import UploadFile
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from content_service.models import CourseFile, FilePart

PART_BYTES = 1024 * 1024


async def save(
    session: AsyncSession, course_id: uuid.UUID, filename: str, upload: UploadFile
) -> None:
    """The caller commits: all of the file is stored, or nothing."""
    await upload.seek(0)
    file = CourseFile(
        course_id=course_id, filename=filename, size_bytes=upload.size or 0, sha256=""
    )
    session.add(file)
    await session.flush()
    digest, n = sha256(), 0
    while part := await upload.read(PART_BYTES):
        digest.update(part)
        await session.execute(insert(FilePart).values(course_id=course_id, n=n, data=part))
        n += 1
    file.sha256 = digest.hexdigest()


async def load(session: AsyncSession, course_id: uuid.UUID) -> bytes | None:
    """One piece per query: a single query would bring them all into memory twice."""
    parts: list[bytes] = []
    one = select(FilePart.data).where(FilePart.course_id == course_id)
    while part := await session.scalar(one.where(FilePart.n == len(parts))):
        parts.append(part)
    return b"".join(parts) or None
