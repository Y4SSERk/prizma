"""Lesson pipeline I as a LangGraph graph: parse -> chunk -> analyze -> refine.

CPU steps run in a thread so the worker's event loop stays responsive. Week 3 extends this
graph with per-level format generation (fan-out with ``Send``).
"""

import asyncio
import logging
import time
from dataclasses import asdict
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from content_service.pipeline.analysis import Candidate, extract_candidates
from content_service.pipeline.chunking import ChunkData, build_chunks, to_blocks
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
    chunks = await asyncio.to_thread(lambda: build_chunks(to_blocks(state["pages"])))
    return {"chunks": chunks, "timings": _timed(state, "chunk", start)}


async def analyze(state: PipelineState) -> PipelineState:
    start = time.perf_counter()
    cands = await asyncio.to_thread(extract_candidates, state["chunks"], DIGEST_CANDIDATES)
    return {"candidates": cands, "timings": _timed(state, "analyze", start)}


def make_refine(llm: LLMClient | None):
    async def refine(state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        cands = state["candidates"]
        headings = list(dict.fromkeys(c.heading for c in state["chunks"] if c.heading))
        if llm is not None and cands:
            digest = build_digest(headings, cands)

            def parse(raw: object) -> list[FinalConcept]:
                return validate_refinement(LLMConcepts.model_validate(raw), cands)

            # Primary (fast hosted model): names, grounded definitions and prerequisites.
            # Fallback (slow local model): ids and prerequisites only, ~10x less output;
            # names and definitions then come from the document's own sentences.
            attempts = [
                ({"primary"}, system_prompt(), "course_concepts", RESPONSE_SCHEMA, 4096),
                (
                    {"fallback"},
                    system_prompt(MAX_CONCEPTS_COMPACT, compact=True),
                    "course_concepts_compact",
                    COMPACT_SCHEMA,
                    1024,
                ),
            ]
            for only, prompt, name, schema, max_tokens in attempts:
                try:
                    concepts, call = await llm.structured(
                        system=prompt,
                        user=digest,
                        schema_name=name,
                        schema=schema,
                        parse=parse,
                        max_tokens=max_tokens,
                        only=only,
                    )
                except LLMUnavailable as exc:
                    log.warning(
                        "LLM step unavailable", extra={"endpoints": sorted(only), "error": str(exc)}
                    )
                    continue
                if concepts:
                    return {
                        "concepts": concepts,
                        "concept_source": call.endpoint,
                        "llm": {**asdict(call), "prompt_version": PROMPT_VERSION},
                        "timings": _timed(state, "refine", start),
                    }
                log.warning("LLM selected no valid concept", extra={"endpoints": sorted(only)})
        return {
            "concepts": degraded_concepts(cands),
            "concept_source": "degraded",
            "llm": None,
            "timings": _timed(state, "refine", start),
        }

    return refine


def build_graph(llm: LLMClient | None):
    graph = StateGraph(PipelineState)
    graph.add_node("parse", parse)
    graph.add_node("chunk", chunk)
    graph.add_node("analyze", analyze)
    graph.add_node("refine", make_refine(llm))
    graph.add_edge(START, "parse")
    graph.add_edge("parse", "chunk")
    graph.add_edge("chunk", "analyze")
    graph.add_edge("analyze", "refine")
    graph.add_edge("refine", END)
    return graph.compile()
