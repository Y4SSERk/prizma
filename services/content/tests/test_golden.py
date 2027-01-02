import os
from datetime import UTC, datetime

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
    assert rerun["score"] == first["score"]  # and the same lessons get the same score


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("PRIZMA_GOLDEN") != "1", reason="set PRIZMA_GOLDEN=1")
async def test_golden_set_does_not_regress():
    """Five PDFs a night, the whole set in five: all 25 would take the day's free quota."""
    tonight = [p.id for p in load_manifest()][datetime.now(UTC).toordinal() % 5 :: 5]
    assert await golden.run(sections_limit=1, update_baseline=False, only=tonight) == 0


def test_pass_rate_counts_formats_over_the_whole_set():
    results = [{"nli_checked": 12, "nli_flagged": 0}, {"nli_checked": 8, "nli_flagged": 1}, {}]
    assert golden.pass_rate(results) == 0.95
    assert golden.pass_rate([{}]) is None  # nothing was checked: no claim is made


async def test_score_pdf_checks_what_the_source_supports(sample_pdf, fake_llm):
    class Nothing:
        async def entailment(self, pairs):
            return [0.0] * len(pairs)

    out = await golden.score_pdf(sample_pdf, fake_llm.client(), MemoryCache(), 1, Nothing())
    assert out["nli_checked"] == 6 and out["nli_flagged"] <= 6


def test_the_set_holds_25_different_pdfs():
    pdfs = load_manifest()
    assert len({p.id for p in pdfs}) == len({p.sha256 for p in pdfs}) == 25


async def test_waits_for_the_quota_instead_of_scoring_nothing(monkeypatch, capsys, tmp_path):
    pdf = golden.GoldenPdf(
        "a", "A", "https://x", "free", golden.hashlib.sha256(b"%PDF").hexdigest()
    )
    (tmp_path / "a.pdf").write_bytes(b"%PDF")
    answers = [{"out_of_quota": True, "score": None}, {"out_of_quota": False, "score": 80.0}]

    async def score(*_):
        return answers.pop(0)

    for name, value in {
        "PDF_DIR": tmp_path,
        "CACHE_FILE": tmp_path / "cache.json",
        "BASELINE": tmp_path / "baseline.json",
        "QUOTA_PAUSE": 0,
        "load_manifest": lambda: [pdf],
        "load_nli": lambda: None,
        "build_llm": lambda *_: None,
        "score_pdf": score,
    }.items():
        monkeypatch.setattr(golden, name, value)
    assert await golden.run(1, True, wait_hours=1) == 0
    assert "waiting" in capsys.readouterr().out
    assert golden.json.loads((tmp_path / "baseline.json").read_text())["pdfs"]["a"]["score"] == 80
