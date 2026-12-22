import os

import pytest

from content_service import golden
from content_service.cache import MemoryCache
from content_service.golden import compare, concept_coverage, golden_score, load_manifest


def test_score_formula():
    assert golden_score(1.0, 1.0, 1.0) == 100.0
    assert golden_score(1.0, 0.5, 0.0) == 50.0


def test_concept_coverage_is_case_insensitive():
    assert concept_coverage(["ATP", "Calvin cycle"], ["the calvin cycle uses atp"]) == 1.0
    assert concept_coverage(["ATP", "Rubisco"], ["ATP only"]) == 0.5
    assert concept_coverage([], []) == 1.0


def test_compare_flags_drops_and_missing_pdfs():
    baseline = {"a": {"score": 80.0}, "b": {"score": 70.0}, "c": {"score": 60.0}}
    results = {"a": {"score": 79.0}, "b": {"score": 60.0}}
    assert compare(results, baseline) == ["b: score 60.0 < baseline 70.0", "c: not scored"]


def test_manifest_entries_are_complete():
    for pdf in load_manifest():
        assert pdf.source_url.startswith("https://")
        assert len(pdf.sha256) == 64 and pdf.license


async def test_score_pdf_and_cached_rerun(sample_pdf, fake_llm):
    cache = MemoryCache()
    llm = fake_llm.client()
    first = await golden.score_pdf(sample_pdf, llm, cache, sections_limit=2)
    assert first["valid_rate"] == 1.0 and first["llm_calls"] > 0
    assert 0 <= first["score"] <= 100
    rerun = await golden.score_pdf(sample_pdf, llm, cache, sections_limit=2)
    assert rerun["llm_calls"] == 0 and rerun["tokens"] == 0  # a rerun is a cache hit


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("PRIZMA_GOLDEN") != "1", reason="set PRIZMA_GOLDEN=1")
async def test_golden_set_does_not_regress():
    assert await golden.run(sections_limit=2, update_baseline=False) == 0
