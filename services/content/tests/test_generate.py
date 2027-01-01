from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from content_service.cache import MemoryCache
from content_service.pipeline.chunking import build_chunks, to_blocks
from content_service.pipeline.generate import (
    PROMPTS,
    RESPONSE_SCHEMA,
    FormatGenerator,
    _Format,
    build_generation_graph,
    build_sections,
    clean_format,
    format_text,
    grounding,
    load_prompts,
    summarize,
    valid_mermaid,
)
from content_service.pipeline.pdf import extract_pages
from content_service.pipeline.routing import INTELLIGENCES

INTEL = ["linguistic", "spatial", "interpersonal"]


def _sections(pdf):
    return build_sections(build_chunks(to_blocks(extract_pages(pdf, 80))))


def test_prompts_cover_all_intelligences_with_a_full_example():
    assert set(PROMPTS.intelligences) == set(INTELLIGENCES)
    for cfg in PROMPTS.intelligences.values():
        assert cfg["examples"]
        for example in cfg["examples"].values():
            # The model copies their length: a thin example gives thin lessons.
            assert len(example["blocks"]) >= 3 and len(format_text(example).split()) >= 100
            assert {b["kind"] for b in example["blocks"]} <= set(cfg["blocks"])
    assert len(PROMPTS.version) == 12
    assert load_prompts().version == PROMPTS.version  # stable across loads


def test_system_prompt_holds_only_the_lesson_intelligences_and_all_levels():
    system = PROMPTS.system_for(INTEL)
    assert "## spatial" in system and "## musical" not in system
    for level in ("Data:", "Information:", "Knowledge:", "Wisdom:"):
        assert level in system
    # Stable prefix for provider caching: same lesson, same system prompt.
    assert PROMPTS.system_for(INTEL) == system


def test_schema_is_strict():
    fmt = RESPONSE_SCHEMA["properties"]["formats"]["items"]
    assert fmt["additionalProperties"] is False
    assert set(fmt["required"]) == set(fmt["properties"])


def test_sections_group_chunks_and_hash_text(sample_pdf, pdf_factory):
    sections = _sections(sample_pdf)
    assert [s.ord for s in sections] == list(range(len(sections)))
    assert sorted(o for s in sections for o in s.chunk_ords) == [0, 1, 2, 3]
    assert all(s.token_estimate <= 1600 for s in sections)
    assert _sections(sample_pdf)[0].text_hash == sections[0].text_hash  # deterministic
    long = pdf_factory(
        [[f"{n} Topic {n}", "", "Cells store energy in molecules. " * 120] for n in range(1, 4)]
    )
    assert len(_sections(long)) == 3  # big sections never merge across headings


@pytest.mark.parametrize(
    ("code", "ok"),
    [
        ('flowchart TD\n  A["Sun"] --> B["Vapour"]', True),
        ('mindmap\n  root(("Cell"))\n    "ATP"', True),
        ('graph LR\n  A --> B\n  click A "https://evil.test"', False),
        ('%%{init: {"securityLevel": "loose"}}%%\nflowchart TD\n  A --> B', False),
        ('flowchart TD\n  A["<img src=x onerror=alert(1)>"]', False),
        ("sequenceDiagram\n  A->>B: hi", False),
        ("", False),
    ],
)
def test_mermaid_validation(code, ok):
    assert valid_mermaid(code) is ok


def test_clean_format_drops_disallowed_and_broken_blocks():
    fmt = _Format.model_validate(
        {
            "intelligence": "linguistic",
            "level": "data",
            "title": "  Key   words ",
            "blocks": [
                {"kind": "diagram", "text": "flowchart TD\n A --> B"},  # not allowed here
                {"kind": "paragraph", "text": "  Plants   make glucose. "},
                {"kind": "bullets", "items": ["", "  ATP stores energy "]},
                {"kind": "question", "items": []},  # empty: dropped
            ],
            "source_chunks": [99, 1],
        }
    )
    out = clean_format(fmt, PROMPTS.intelligences["linguistic"]["blocks"], [0, 1, 2])
    assert out["title"] == "Key words"
    assert [b["kind"] for b in out["blocks"]] == ["paragraph", "bullets"]
    assert out["blocks"][0]["text"] == "Plants make glucose."
    assert out["blocks"][1]["items"] == ["ATP stores energy"]
    assert out["source_chunks"] == [1]  # unknown chunk ids removed


def test_clean_format_rejects_empty_and_bad_tables():
    bad = _Format.model_validate(
        {
            "intelligence": "naturalistic",
            "level": "data",
            "blocks": [{"kind": "table", "items": ["no pipes here"]}],
        }
    )
    assert clean_format(bad, ["table"], [0]) is None


def test_grounding_rewards_source_words():
    content = {
        "title": "Glucose",
        "blocks": [
            {
                "kind": "paragraph",
                "heading": "",
                "text": "Plants convert light into glucose.",
                "items": [],
            }
        ],
    }
    assert grounding(content, "Plants convert light energy into glucose.", []) == 1.0
    made_up = {
        "title": "Quasars",
        "blocks": [
            {"kind": "paragraph", "heading": "", "text": "Quasars emit radio bursts.", "items": []}
        ],
    }
    assert grounding(made_up, "Plants convert light energy into glucose.", []) < 0.5


async def test_generates_once_then_serves_from_cache(sample_pdf, fake_llm):
    cache = MemoryCache()
    gen = FormatGenerator(fake_llm.client(), cache)
    graph = build_generation_graph(gen)
    state = {
        "sections": _sections(sample_pdf),
        "intelligences": INTEL,
        "levels": ["data", "information"],
        "concepts": ["ATP"],
        "results": [],
    }
    first = summarize((await graph.ainvoke(state))["results"])
    n = len(state["sections"])
    assert first["generated"] == 6 * n and first["missing"] == 0
    assert fake_llm.count("lesson_formats") == n  # one call per section for all 6 formats
    again = summarize((await graph.ainvoke(state))["results"])
    assert again["cached"] == 6 * n and again["calls"] == 0
    assert fake_llm.count("lesson_formats") == n


async def test_new_level_only_generates_that_level(sample_pdf, fake_llm):
    cache = MemoryCache()
    gen = FormatGenerator(fake_llm.client(), cache)
    section = _sections(sample_pdf)[0]
    await gen.ensure_section(section, INTEL, ["data"], [])
    result = await gen.ensure_section(section, INTEL, ["data", "knowledge"], [])
    assert (result.cached, result.generated) == (3, 3)


async def test_missing_formats_are_retried_once(sample_pdf, fake_llm):
    fake_llm.drop = {("spatial", "data")}
    gen = FormatGenerator(fake_llm.client(), MemoryCache())
    result = await gen.ensure_section(_sections(sample_pdf)[0], INTEL, ["data"], [])
    assert result.generated == 2
    assert result.missing == [("spatial", "data")]
    # Original call, then one retry for the gap (primary, then secondary, both omit it again).
    assert fake_llm.count("lesson_formats") == 3


async def test_quota_exhausted_reports_retry_after(sample_pdf, fake_llm):
    fake_llm.format_response = httpx.Response(429, headers={"retry-after": "1800"})
    gen = FormatGenerator(fake_llm.client(), MemoryCache(), max_wait=60)
    result = await gen.ensure_section(_sections(sample_pdf)[0], INTEL, ["data"], [])
    assert result.generated == 0 and len(result.missing) == 3
    assert result.retry_after == 1800
    # Format calls never fall back to the slow local model.
    assert fake_llm.count("lesson_formats") == 2  # primary + secondary only


async def test_truncated_batches_are_split(sample_pdf, fake_llm):
    responses = iter(
        [
            httpx.Response(
                200, json={"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
            )
        ]
        * 2
    )
    original = fake_llm.handler

    def handler(request):
        if "lesson_formats" in request.content.decode() and (r := next(responses, None)):
            return r
        return original(request)

    fake_llm.handler = handler
    gen = FormatGenerator(fake_llm.client(), MemoryCache())
    result = await gen.ensure_section(_sections(sample_pdf)[0], INTEL, ["data", "information"], [])
    assert result.generated == 6 and result.missing == []
    assert len(result.calls) == 2  # the 6 formats arrived in two halves


def test_long_pdfs_get_longer_sections_not_more_calls():
    def chunks(count: int) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                ord=i,
                heading=f"Heading {i}",
                text="text",
                page_start=i,
                page_end=i,
                token_estimate=300,
                chunk_hash=str(i),
            )
            for i in range(count)
        ]

    assert len(build_sections(chunks(6))) == 6  # short: one section per heading
    long = build_sections(chunks(50))
    assert len(long) <= 12
    assert max(s.token_estimate for s in long) <= 1800
    assert [o for s in long for o in s.chunk_ords] == list(range(50))  # nothing lost


async def test_thin_formats_are_written_once_more(sample_pdf, fake_llm):
    """A diagram of two boxes is valid, but nobody learns from it."""
    fake_llm.thin = True
    section = max(_sections(sample_pdf), key=lambda s: s.token_estimate)
    chunks = [(o, " ".join([text] * 3)) for o, text in section.chunks]
    section = replace(section, chunks=chunks)
    gen = FormatGenerator(fake_llm.client(), MemoryCache())
    result = await gen.ensure_section(section, INTEL, ["data"], [])
    assert fake_llm.count("lesson_formats") == 2
    # Still thin the second time: kept, because a short format beats none.
    assert (result.generated, result.regenerated, result.missing) == (3, 3, [])


async def test_short_sections_may_have_short_formats(sample_pdf, fake_llm):
    fake_llm.thin = True
    section = replace(_sections(sample_pdf)[0], chunks=[(0, "Plants turn light into glucose.")])
    gen = FormatGenerator(fake_llm.client(), MemoryCache())
    await gen.ensure_section(section, INTEL, ["data"], [])
    assert fake_llm.count("lesson_formats") == 1
