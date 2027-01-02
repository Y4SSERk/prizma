import pytest

from content_service.pipeline.chunking import (
    MAX_TOKENS,
    Block,
    build_chunks,
    chunk_hash,
    is_heading,
    lesson_chunks,
    to_blocks,
)
from content_service.pipeline.pdf import PdfRejected, extract_pages, looks_like_pdf


def test_magic_bytes():
    assert looks_like_pdf(b"%PDF-1.7\n...")
    assert looks_like_pdf(b"\xef\xbb\xbf%PDF-1.4")  # junk before the header is tolerated
    assert not looks_like_pdf(b"PK\x03\x04 zip file")
    assert not looks_like_pdf(b"")


def test_extracts_pages_and_strips_running_lines(sample_pdf):
    pages = extract_pages(sample_pdf, max_pages=80)
    assert [p.number for p in pages] == [1, 2, 3, 4]
    all_lines = [line for p in pages for line in p.lines]
    assert "Biology 101" not in all_lines  # running header on every page
    assert not any(line.strip() in {"1", "2", "3", "4"} for line in all_lines)  # page numbers
    assert "1 Photosynthesis" in pages[0].lines


def test_rejects_too_many_pages(pdf_factory):
    data = pdf_factory([["Some text on a page with enough words to count."]] * 6)
    with pytest.raises(PdfRejected, match="6 pages; the limit is 5"):
        extract_pages(data, max_pages=5)


def test_rejects_pdf_without_text_layer(pdf_factory):
    with pytest.raises(PdfRejected, match="no readable text"):
        extract_pages(pdf_factory([[""], [""], [""]]), max_pages=80)


def test_rejects_garbage_bytes():
    with pytest.raises(PdfRejected, match="unreadable"):
        extract_pages(b"%PDF-1.4 this is not really a pdf", max_pages=80)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("1 Photosynthesis", True),
        ("2.3.1 The Calvin Cycle", True),
        ("Chapter 4 Cell Biology", True),
        ("CELLULAR RESPIRATION", True),
        ("Light-Dependent Reactions", True),
        ("Photosynthesis is the process by which plants make food.", False),
        ("the light reactions", False),
        (
            "This line is far too long to be a heading because headings are short and to the point",
            False,
        ),
    ],
)
def test_heading_detection(line, expected):
    assert is_heading(line, "Next line starts a sentence.") is expected


def test_blocks_join_wrapped_lines_and_hyphenation(pdf_factory):
    pages = extract_pages(
        pdf_factory(
            [
                [
                    "1 Energy",
                    "",
                    "Plants store energy in glu-",
                    "cose molecules, which cells later break",
                    "down for fuel.",
                ]
            ]
        ),
        max_pages=80,
    )
    blocks = to_blocks(pages)
    assert blocks[0].kind == "heading"
    assert (
        blocks[1].text
        == "Plants store energy in glucose molecules, which cells later break down for fuel."
    )


def test_chunks_keep_heading_pages_and_size(sample_pdf):
    chunks = build_chunks(to_blocks(extract_pages(sample_pdf, max_pages=80)))
    assert [c.heading for c in chunks] == [
        "1 Photosynthesis",
        "1.1 Light-Dependent Reactions",
        "1.2 The Calvin Cycle",
        "2 Cellular Respiration",
    ]
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 2), (3, 3), (4, 4)]
    assert [c.ord for c in chunks] == [0, 1, 2, 3]
    assert all(c.token_estimate <= MAX_TOKENS for c in chunks)


def test_long_sections_split_under_max(pdf_factory):
    sentence = "Enzymes lower the activation energy of reactions in living cells. "
    pages = extract_pages(pdf_factory([["1 Enzymes", "", sentence * 120]]), max_pages=80)
    chunks = build_chunks(to_blocks(pages))
    assert len(chunks) > 1
    assert all(c.token_estimate <= MAX_TOKENS for c in chunks)
    assert all(c.heading == "1 Enzymes" for c in chunks)


def test_chunk_hash_ignores_case_and_spacing():
    assert chunk_hash("The  Calvin\ncycle") == chunk_hash("the calvin cycle")
    assert chunk_hash("a") != chunk_hash("b")


def test_lessons_skip_contents_pages_and_cut_oversized_chunks():
    contents = " ".join(f"Chapter {i} {'.' * 60} {i}" for i in range(40))
    wall = " ".join(f"word{i}" for i in range(4000))  # a table: no sentence to cut at
    prose = "Evaporation turns liquid water into vapour when the sun heats the sea. " * 12
    blocks = [Block("paragraph", t, page) for page, t in enumerate((contents, prose, wall), 1)]
    chunks = lesson_chunks(blocks)
    assert not any("....." in c.text for c in chunks)
    assert max(c.token_estimate for c in chunks) < 600
    assert [c.ord for c in chunks] == list(range(len(chunks)))
    joined = " ".join(c.text for c in chunks)
    assert all(f"word{i}" in joined for i in (0, 1999, 3999))


def test_a_pdf_of_contents_only_still_gives_chunks():
    contents = " ".join(f"Chapter {i} {'.' * 60} {i}" for i in range(40))
    assert lesson_chunks([Block("paragraph", contents, 1)])
