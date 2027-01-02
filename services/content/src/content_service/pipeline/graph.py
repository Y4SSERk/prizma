"""Lesson pipeline I as a LangGraph graph: parse -> chunk -> analyze -> refine.

CPU steps run in a thread so the worker's event loop stays responsive. Format
generation runs as its own job and graph (``pipeline/generate.py``).
"""

import asyncio
import logging
import time
from dataclasses import asdict
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from content_service.cache import Cache, CachedResponse, sha256_hex
from content_service.pipeline.analysis import Candidate, extract_candidates
from content_service.pipeline.chunking import ChunkData, lesson_chunks, to_blocks
from content_service.pipeline.draft import pick_concepts
from content_service.pipeline.llm import LLMClient, LLMUnavailable
from content_service.pipeline.pdf import Page, extract_pages
from content_service.pipeline.refine import (
    COMPACT_SCHEMA,
    PROMPT_VERSION,
    RESPONSE_SCHEMA,
    FinalConcept,
    LLMConcepts,
    build_digest,
    degraded_concepts,
    system_prompt,
    validate_refinement,
)

log = logging.getLogger(__name__)

DIGEST_CANDIDATES = 60
MAX_CONCEPTS_COMPACT = 20


class PipelineState(TypedDict, total=False):
    pdf: bytes
    max_pages: int
    pages: list[Page]
    chunks: list[ChunkData]
    candidates: list[Candidate]
    concepts: list[FinalConcept]
    concept_source: str  # primary | fallback | degraded
    llm: dict[str, Any] | None
    timings: dict[str, float]


def _timed(state: PipelineState, step: str, start: float) -> dict[str, float]:
    return {**state.get("timings", {}), step: round(time.perf_counter() - start, 3)}


async def parse(state: PipelineState) -> PipelineState:
    start = time.perf_counter()
    pages = await asyncio.to_thread(extract_pages, state["pdf"], state["max_pages"])
    return {"pages": pages, "timings": _timed(state, "parse", start)}


async def chunk(state: PipelineState) -> PipelineState:
    start = time.perf_counter()
    chunks = await asyncio.to_thread(lambda: lesson_chunks(to_blocks(state["pages"])))
    return {"chunks": chunks, "timings": _timed(state, "chunk", start)}


async def analyze(state: PipelineState) -> PipelineState:
    start = time.perf_counter()
    cands = await asyncio.to_thread(extract_candidates, state["chunks"], DIGEST_CANDIDATES)
    return {"candidates": cands, "timings": _timed(state, "analyze", start)}


def make_refine(llm: LLMClient | None, cache: Cache | None = None):
    async def refine(state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        cands = state["candidates"]
        headings = list(dict.fromkeys(c.heading for c in state["chunks"] if c.heading))
        if llm is not None and cands:
            digest = build_digest(headings, cands)

            def parse(raw: object) -> list[FinalConcept]:
                return validate_refinement(LLMConcepts.model_validate(raw), cands)

            # Hosted models: names, grounded definitions and prerequisites. If that fails (an answer
            # cut off, for instance), ids and prerequisites only, ~10x less output: names and
            # definitions then come from the document's own sentences. The local model
            # needs minutes for that, so it only chooses from the names, at the end.
            attempts = [
                (
                    {"primary", "secondary"},
                    system_prompt(),
                    "course_concepts",
                    RESPONSE_SCHEMA,
                    4096,
                ),
                (
                    {"primary", "secondary"},
                    system_prompt(MAX_CONCEPTS_COMPACT, compact=True),
                    "course_concepts_compact",
                    COMPACT_SCHEMA,
                    1536,
                ),
            ]
            keys = [sha256_hex(PROMPT_VERSION, a[2], a[1], digest) for a in attempts]

            # Same digest as an earlier upload (same PDF text): reuse, 0 tokens.
            if cache is not None:
                for key in keys:
                    hit = await cache.get_response(key)
                    if hit is None:
                        continue
                    try:
                        concepts = parse(hit.response)
                    except ValueError:
                        continue
                    if concepts:
                        return {
                            "concepts": concepts,
                            "concept_source": hit.endpoint,
                            "llm": {
                                "endpoint": hit.endpoint,
                                "model": hit.model,
                                "cache_hit": True,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "prompt_version": PROMPT_VERSION,
                            },
                            "timings": _timed(state, "refine", start),
                        }

            for (only, prompt, name, schema, max_tokens), key in zip(attempts, keys, strict=True):
                raw_box: list[object] = []

                def keep_raw(raw: object, box: list[object] = raw_box) -> list[FinalConcept]:
                    box.append(raw)
                    return parse(raw)

                try:
                    concepts, call = await llm.structured(
                        system=prompt,
                        user=digest,
                        schema_name=name,
                        schema=schema,
                        parse=keep_raw,
                        max_tokens=max_tokens,
                        only=only,
                        # The first lesson is written meanwhile: the larger model's minute is its.
                        prefer="secondary",
                    )
                except LLMUnavailable as exc:
                    log.warning(
                        "LLM step unavailable", extra={"endpoints": sorted(only), "error": str(exc)}
                    )
                    continue
                if concepts:
                    if cache is not None:
                        await cache.put_response(
                            key, CachedResponse(call.endpoint, call.model, raw_box[-1])
                        )
                    return {
                        "concepts": concepts,
                        "concept_source": call.endpoint,
                        "llm": {**asdict(call), "prompt_version": PROMPT_VERSION},
                        "timings": _timed(state, "refine", start),
                    }
                log.warning("LLM selected no valid concept", extra={"endpoints": sorted(only)})
            if picked := await pick_concepts(llm, cands, headings):
                return {
                    "concepts": degraded_concepts(picked),
                    "concept_source": "fallback",
                    "llm": None,
                    "timings": _timed(state, "refine", start),
                }
        return {
            "concepts": degraded_concepts(cands),
            "concept_source": "degraded",
            "llm": None,
            "timings": _timed(state, "refine", start),
        }

    return refine


def build_graph(llm: LLMClient | None, cache: Cache | None = None):
    graph = StateGraph(PipelineState)
    graph.add_node("parse", parse)
    graph.add_node("chunk", chunk)
    graph.add_node("analyze", analyze)
    graph.add_node("refine", make_refine(llm, cache))
    graph.add_edge(START, "parse")
    graph.add_edge("parse", "chunk")
    graph.add_edge("chunk", "analyze")
    graph.add_edge("analyze", "refine")
    graph.add_edge("refine", END)
    return graph.compile()
