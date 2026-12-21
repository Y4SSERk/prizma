"""Exit gates (spec section 10), against the real primary LLM.

- Week 2: a 30-page PDF gives chunks + concepts in under 20 s.
- Week 3: the first formats are readable in under 60 s, and rerunning the PDF is a cache hit.

Calls the real primary LLM, so it is opt-in: PRIZMA_EXIT_GATE=1 and LLM_PRIMARY_KEY set
(read from the environment or .env). Point PRIZMA_EXIT_GATE_PDF at a real course PDF to test
with it; otherwise a generated 30-page biology course is used.
"""

import os
import time
from pathlib import Path

import httpx
import pytest

from content_service.cache import MemoryCache
from content_service.config import ContentSettings
from content_service.pipeline.generate import FormatGenerator, build_sections, summarize
from content_service.pipeline.graph import build_graph
from content_service.pipeline.routing import DEFAULT_PROFILE, top_intelligences
from content_service.worker import build_llm

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("PRIZMA_EXIT_GATE") != "1", reason="set PRIZMA_EXIT_GATE=1"),
]

SECTIONS = [
    (
        "Photosynthesis",
        "Photosynthesis is the process by which plants convert light energy into "
        "chemical energy stored in glucose.",
    ),
    (
        "Chloroplasts",
        "A chloroplast is an organelle that contains chlorophyll and carries out photosynthesis.",
    ),
    (
        "Cellular Respiration",
        "Cellular respiration is the process by which cells break down "
        "glucose to release energy as ATP.",
    ),
    (
        "Glycolysis",
        "Glycolysis is the first stage of cellular respiration and takes place in the cytoplasm.",
    ),
    (
        "The Krebs Cycle",
        "The Krebs cycle is a series of reactions in the mitochondrion that "
        "oxidizes acetyl-CoA to carbon dioxide.",
    ),
    (
        "Electron Transport Chain",
        "The electron transport chain is a group of proteins in the "
        "inner mitochondrial membrane that uses NADH to pump protons.",
    ),
    ("Enzymes", "An enzyme is a protein that lowers the activation energy of a reaction."),
    (
        "DNA Replication",
        "DNA replication is the process of copying a DNA molecule before cell division.",
    ),
    ("Transcription", "Transcription is the synthesis of messenger RNA from a DNA template."),
    (
        "Translation",
        "Translation is the process by which ribosomes build a protein from messenger RNA.",
    ),
]
FILLER = (
    "Students should connect this idea to the previous sections. Experiments in the laboratory "
    "show how temperature and pH change the rate of the reactions described here. The diagram "
    "summarises the inputs and outputs, and the review questions at the end check understanding. "
)


def _thirty_page_course() -> list[list[str]]:
    pages = []
    for n in range(30):
        title, definition = SECTIONS[n // 3]
        lines = [f"Cell Biology, page {n + 1}"]
        if n % 3 == 0:
            lines += [f"{n // 3 + 1} {title}", ""]
        lines += [definition + " " + FILLER * 4, "", FILLER * 3]
        pages.append(lines)
    return pages


def _read(path: str) -> bytes:
    return Path(path).read_bytes()


async def test_thirty_page_pdf_under_twenty_seconds(pdf_factory):
    settings = ContentSettings(_env_file=Path(__file__).parents[3] / ".env")
    if not settings.llm_primary_key:
        pytest.skip("LLM_PRIMARY_KEY is not set")
    source = os.environ.get("PRIZMA_EXIT_GATE_PDF")
    pdf = _read(source) if source else pdf_factory(_thirty_page_course())

    async with httpx.AsyncClient() as client:
        graph = build_graph(build_llm(settings, client))
        start = time.perf_counter()
        state = await graph.ainvoke({"pdf": pdf, "max_pages": 80, "timings": {}})
        elapsed = time.perf_counter() - start

    print(
        f"\n{len(state['pages'])} pages, {len(state['chunks'])} chunks, "
        f"{len(state['concepts'])} concepts via {state['concept_source']} in {elapsed:.1f}s "
        f"{state['timings']}"
    )
    assert len(state["pages"]) >= 30 or source
    assert state["chunks"] and len(state["concepts"]) >= 10
    assert state["concept_source"] == "primary"
    assert elapsed < 20


async def test_first_formats_under_sixty_seconds_and_rerun_is_free(pdf_factory):
    settings = ContentSettings(_env_file=Path(__file__).parents[3] / ".env")
    if not settings.llm_primary_key:
        pytest.skip("LLM_PRIMARY_KEY is not set")
    source = os.environ.get("PRIZMA_EXIT_GATE_PDF")
    pdf = _read(source) if source else pdf_factory(_thirty_page_course())
    cache = MemoryCache()
    intelligences = top_intelligences(DEFAULT_PROFILE)

    async def first_formats(llm):
        state = await build_graph(llm, cache).ainvoke({"pdf": pdf, "max_pages": 80, "timings": {}})
        first = build_sections(state["chunks"])[0]
        generator = FormatGenerator(llm, cache)
        result = await generator.ensure_section(
            first, intelligences, ["data", "information"], [c.name for c in state["concepts"]]
        )
        return state, result

    async with httpx.AsyncClient() as client:
        llm = build_llm(settings, client)
        start = time.perf_counter()
        _state, result = await first_formats(llm)
        elapsed = time.perf_counter() - start
        rerun_start = time.perf_counter()
        state2, again = await first_formats(llm)
        rerun = time.perf_counter() - rerun_start

    print(f"\nfirst formats: {result.generated} in {elapsed:.1f}s {summarize([result])}")
    print(f"rerun: {rerun:.2f}s, concepts {state2['llm']}, formats cached {again.cached}")
    assert result.generated == 6 and not result.missing
    assert elapsed < 60
    assert state2["llm"]["cache_hit"] is True
    assert again.cached == 6 and again.generated == 0 and not again.calls
