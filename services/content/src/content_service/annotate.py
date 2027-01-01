"""Embeddings, DIKW tags and near-duplicate sections (spec section 9), before generation.

Fills only what is missing, so it also catches up courses uploaded while inference-service was
down or before a DIKW model was promoted.
"""

import re
import uuid
from operator import mul
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from content_service.inference import InferenceClient, InferenceUnavailable
from content_service.models import Chunk, Course, Section

NEAR_DUPLICATE = 0.97
MAX_OTHER_COURSES = 10
# Embeddings barely move when a number or a "not" changes, but the lesson would be wrong.
EXACT_TOKENS = re.compile(
    r"\d+(?:[.,]\d+)*|\b(?:not|no|never|without|cannot)\b|n['\u2019]t\b", re.I
)


def exact_tokens(text: str) -> list[str]:
    return sorted(t.lower() for t in EXACT_TOKENS.findall(text))


def near_duplicate(a: list[Chunk], b: list[Chunk]) -> bool:
    """Same number of chunks, each pair nearly identical (vectors are L2-normalised)."""
    return len(a) == len(b) > 0 and all(
        x.embedding is not None
        and y.embedding is not None
        and x.embedder == y.embedder
        and exact_tokens(x.text) == exact_tokens(y.text)
        and sum(map(mul, x.embedding, y.embedding)) >= NEAR_DUPLICATE
        for x, y in zip(a, b, strict=True)
    )


async def annotate_course(
    sessionmaker: async_sessionmaker[AsyncSession],
    inference: InferenceClient | None,
    course_id: uuid.UUID,
    ords: list[int],
) -> dict[str, Any]:
    """Annotate the chunks ``ords``, those of the sections about to be written. Never raises for an
    unavailable service: the lesson is generated without the extras."""
    result: dict[str, Any] = {"embedded": 0, "tagged": 0, "reused_sections": 0}
    if inference is None:
        return result
    query = (
        select(Chunk).where(Chunk.course_id == course_id, Chunk.ord.in_(ords)).order_by(Chunk.ord)
    )
    async with sessionmaker() as session:
        chunks = list(await session.scalars(query))
    try:
        if todo := [c for c in chunks if c.embedding is None]:
            vectors, version = await inference.embed([c.text for c in todo])
            async with sessionmaker() as session, session.begin():
                for chunk, vector in zip(todo, vectors, strict=True):
                    row = await session.get(Chunk, chunk.id)
                    if row is not None:
                        row.embedding, row.embedder = vector, version
            result["embedded"] = len(todo)
            result["reused_sections"] = await _link_near_duplicates(sessionmaker, course_id)
            async with sessionmaker() as session:
                chunks = list(await session.scalars(query))
        if todo := [c for c in chunks if c.dikw_level is None and c.embedding is not None]:
            levels = await inference.dikw([c.embedding for c in todo])
            async with sessionmaker() as session, session.begin():
                for chunk, level in zip(todo, levels, strict=True):
                    row = await session.get(Chunk, chunk.id)
                    if row is not None:
                        row.dikw_level = level
            result["tagged"] = len(todo)
    except InferenceUnavailable as exc:
        result["inference_error"] = str(exc)
    return result


async def _link_near_duplicates(
    sessionmaker: async_sessionmaker[AsyncSession], course_id: uuid.UUID
) -> int:
    """Point sections at the cache of a nearly identical section in the same owner's courses.

    Only the same owner: small differences in someone else's private PDF must not leak.
    """
    async with sessionmaker() as session, session.begin():
        owner = await session.scalar(select(Course.owner_id).where(Course.id == course_id))
        others = list(
            await session.scalars(
                select(Course.id)
                .where(Course.owner_id == owner, Course.id != course_id)
                .order_by(Course.created_at.desc())
                .limit(MAX_OTHER_COURSES)
            )
        )
        if not others:
            return 0
        ids = [course_id, *others]
        chunks = {
            (c.course_id, c.ord): c
            for c in await session.scalars(select(Chunk).where(Chunk.course_id.in_(ids)))
        }
        sections = list(await session.scalars(select(Section).where(Section.course_id.in_(ids))))

        def members(s: Section) -> list[Chunk]:
            return [chunks[s.course_id, o] for o in s.chunk_ords if (s.course_id, o) in chunks]

        old = [s for s in sections if s.course_id != course_id]
        exact = {s.text_hash for s in old}
        linked = 0
        for section in sections:
            if section.course_id != course_id or section.text_hash in exact:
                continue
            mine = members(section)
            match = next((s for s in old if near_duplicate(mine, members(s))), None)
            if match is not None:
                section.reuse_hash = match.cache_hash
                linked += 1
        return linked
