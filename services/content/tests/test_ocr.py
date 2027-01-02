"""Scanned pages. Tests that need the real Tesseract are skipped where it is not installed."""

import subprocess

import pytest

from content_service.pipeline import ocr
from content_service.pipeline.pdf import Page, PdfRejected, extract_pages, strip_scanned_edges

needs_tesseract = pytest.mark.skipif(not ocr.available(), reason="tesseract is not installed")


def _tsv(*words: tuple[int, int, float, str]) -> str:
    rows = ["level\tpage\tblock\tpar\tline\tword\tleft\ttop\twidth\theight\tconf\ttext"]
    rows += [f"4\t1\t1\t{p}\t{n}\t0\t0\t0\t9\t9\t-1\t" for p, n, _, _ in words]
    rows += [f"5\t1\t1\t{p}\t{n}\t1\t0\t0\t9\t9\t{c}\t{w}" for p, n, c, w in words]
    return "\n".join(rows)


def test_words_become_lines_and_paragraphs():
    tsv = _tsv((1, 1, 96, "Green"), (1, 1, 95, "plants"), (1, 2, 91, "grow."), (2, 1, 90, "Next"))
    assert ocr.parse_tsv(tsv) == ["Green plants", "grow.", "", "Next"]


def test_smudges_are_dropped_and_unreadable_pages_are_empty():
    assert ocr.parse_tsv(_tsv((1, 1, 95, "Light"), (1, 1, 12, "~|;"), (1, 1, 93, "energy"))) == [
        "Light energy"
    ]
    assert ocr.parse_tsv(_tsv((1, 1, 40, "xq"), (1, 1, 35, "zzj"))) == []
    assert ocr.parse_tsv("") == []


def test_only_pages_without_text_are_read(sample_pdf, scan_pdf, monkeypatch):
    seen = {}

    def fake(images, language):
        seen.update(images)
        return {index: ["Read from the picture of this page."] for index in seen}

    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "read_pages", fake)
    pages = extract_pages(scan_pdf(sample_pdf, {1}), max_pages=80)
    assert list(seen) == [1] and seen[1].startswith(b"P5 ")
    assert [p.scanned for p in pages] == [False, True, False, False]
    assert pages[1].lines == ["Read from the picture of this page."]


def test_a_scan_without_tesseract_is_refused(sample_pdf, scan_pdf, monkeypatch):
    monkeypatch.setattr(ocr, "available", lambda: False)
    with pytest.raises(PdfRejected, match="no readable text"):
        extract_pages(scan_pdf(sample_pdf), max_pages=80)


def test_a_page_that_hangs_or_crashes_is_skipped(monkeypatch):
    def broken(*args, **kwargs):
        raise subprocess.TimeoutExpired("tesseract", 40)

    monkeypatch.setattr(subprocess, "run", broken)
    assert ocr.read_pages([(0, b"P5 1 1 255\n\xff"), (3, b"")]) == {0: [], 3: []}


def test_text_outside_the_page_is_ignored(pdf_factory):
    hidden = "These words were left beside the page by the printer and nobody can read them"
    data = pdf_factory([["Plants turn light into glucose, which feeds them.", "", hidden]])
    # Crop the page just under its first line.
    cropped = data.replace(b"/MediaBox [0 0 595 842]", b"/MediaBox [0 780 595 842]")
    seen = " ".join(extract_pages(cropped, 80)[0].lines)
    assert "glucose" in seen and "printer" not in seen
    everything = " ".join(extract_pages(cropped, 80, visible_only=False)[0].lines)
    assert "printer" in everything  # the training passages keep their hashes


@needs_tesseract
def test_a_scan_reads_like_the_original(sample_pdf, scan_pdf):
    def words(pdf):
        return [w for p in extract_pages(pdf, 80) for line in p.lines for w in line.lower().split()]

    original, scanned = set(words(sample_pdf)), set(words(scan_pdf(sample_pdf)))
    assert len(original & scanned) / len(original) > 0.95


@needs_tesseract
def test_a_picture_without_text_is_refused(pdf_factory, scan_pdf):
    with pytest.raises(PdfRejected, match="no readable text"):
        extract_pages(scan_pdf(pdf_factory([["."], ["-"]])), max_pages=80)


def test_a_footer_read_differently_on_each_page_is_dropped():
    footers = [
        "GPM.NASA.GOV / EDUCATION TWITTER.COM / NASA_RAIN",
        "GPM.NASA.GOV / EDUCATION 1",
        "aD GPM.NASA.GOV/ EDUCATION * TWITTER.COM",
        "GPM NASA GOV EDUCATION ~ TWITTER.COM bad",
    ]
    body = [
        "Water of the oceans evaporates.",
        "The flow of the rivers slows.",
        "Rain is part of the cycle.",
        "Clouds form at the top of the sky.",
    ]
    pages = [
        Page(i + 1, [text, "", foot], scanned=True)
        for i, (text, foot) in enumerate(zip(body, footers, strict=True))
    ]
    assert [[x for x in p.lines if x] for p in strip_scanned_edges(pages)] == [[b] for b in body]
    typed = [Page(p.number, p.lines) for p in pages]
    assert strip_scanned_edges(typed) == typed  # a text layer is compared exactly, elsewhere
