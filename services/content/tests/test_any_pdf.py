# ruff: noqa: RUF001 (letters of other alphabets are meant here)
"""PDFs as people have them: locked, broken, turned, slides, and in other languages."""

import hashlib
import re

import pytest

from content_service.pipeline import pdf
from content_service.pipeline.analysis import extract_candidates
from content_service.pipeline.chunking import estimate_tokens, lesson_chunks, to_blocks
from content_service.pipeline.generate import build_sections
from content_service.pipeline.language import language, write_in
from content_service.pipeline.pdf import PdfRejected, extract_pages

FRENCH = [
    "La photosynthèse",
    "La photosynthèse est le processus par lequel les plantes transforment l'énergie lumineuse en "
    "énergie chimique. Elle se déroule dans les chloroplastes, qui contiennent la chlorophylle.",
    "",
    "La respiration cellulaire",
    "La respiration cellulaire est un ensemble de réactions qui libèrent l'énergie du glucose. La "
    "respiration cellulaire se déroule dans les mitochondries des cellules.",
]
RUSSIAN = (
    "Фотосинтез — это процесс, при котором растения превращают световую энергию в химическую. Он "
    "происходит в хлоропластах. Фотосинтез даёт кислород, и растения выделяют его в воздух."
)
CHINESE = "光合作用是植物将光能转化为化学能的过程。它发生在叶绿体中。植物吸收二氧化碳，并释放氧气。"


def read(data: bytes):
    return lesson_chunks(to_blocks(extract_pages(data, 600)))


def _rc4(key: bytes, data: bytes) -> bytes:
    s, j = list(range(256)), 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) % 256
        s[i], s[j] = s[j], s[i]
    i = j = 0
    out = bytearray()
    for c in data:
        i = (i + 1) % 256
        j = (j + s[i]) % 256
        s[i], s[j] = s[j], s[i]
        out.append(c ^ s[(s[i] + s[j]) % 256])
    return bytes(out)


def lock(data: bytes, password: bytes) -> bytes:
    """The standard 40-bit encryption of PDF 1.4. Without a password anyone can open the file,
    but copying is not allowed: many publishers' PDFs are like that."""
    filler = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")
    user, file_id, allowed = (password + filler)[:32], b"0123456789abcdef", -4
    owner = _rc4(hashlib.md5((b"owner" + filler)[:32]).digest()[:5], user)  # noqa: S324
    rights = (allowed & 0xFFFFFFFF).to_bytes(4, "little")
    key = hashlib.md5(user + owner + rights + file_id).digest()[:5]  # noqa: S324
    head, tail = data.split(b"xref\n", 1)
    size, root = (int(n) for n in re.search(rb"/Size (\d+) /Root (\d+)", tail).groups())

    def hide(m: re.Match[bytes]) -> bytes:
        own = hashlib.md5(key + int(m[1]).to_bytes(3, "little") + b"\0\0").digest()  # noqa: S324
        return m[1] + m[2] + _rc4(own[:10], m[3]) + b"\nendstream"

    body = re.sub(
        rb"(\d+)( 0 obj\n<< /Length \d+ >>\nstream\n)(.*?)\nendstream", hide, head, flags=re.S
    )
    body += b"%d 0 obj\n<< /Filter /Standard /V 1 /R 2 /O <%s> /U <%s> /P %d >>\nendobj\n" % (
        size,
        owner.hex().encode(),
        _rc4(key, filler).hex().encode(),
        allowed,
    )
    offsets = [m.start() for m in re.finditer(rb"^\d+ 0 obj$", body, re.M)]
    assert len(offsets) == size
    table = b"".join(b"%010d 00000 n \n" % o for o in offsets)
    ident = b"<%s>" % file_id.hex().encode()
    return body + (
        b"xref\n0 %d\n0000000000 65535 f \n%strailer\n<< /Size %d /Root %d 0 R /Encrypt %d 0 R "
        b"/ID [%s %s] >>\nstartxref\n%d\n%%%%EOF\n"
        % (size + 1, table, size + 1, root, size, ident, ident, len(body))
    )


def test_a_pdf_that_forbids_copying_is_read(sample_pdf):
    assert [c.text for c in read(lock(sample_pdf, b""))] == [c.text for c in read(sample_pdf)]


def test_what_cannot_be_read_says_what_to_do(sample_pdf):
    with pytest.raises(PdfRejected, match="locked with a password"):
        extract_pages(lock(sample_pdf, b"secret"), 600)
    with pytest.raises(PdfRejected, match="damaged or incomplete"):
        extract_pages(sample_pdf[: len(sample_pdf) * 2 // 3], 600)
    with pytest.raises(PdfRejected, match="Split it into parts"):
        extract_pages(sample_pdf, 3)


@pytest.mark.parametrize(
    "harm",
    [
        lambda d: re.sub(rb"startxref\n\d+", b"startxref\n7", d),
        lambda d: b"\r\nsaved by a web server\r\n" + d,
        lambda d: d.replace(b"light", b"li\\000ght"),
    ],
    ids=["wrong index", "junk in front", "NUL in the text"],
)
def test_small_damage_is_repaired(sample_pdf, harm):
    text = " ".join(c.text for c in read(harm(sample_pdf)))
    assert "Photosynthesis is the process" in text and "\0" not in text


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_turned_pages_keep_their_lines(sample_pdf, turn):
    turned = sample_pdf.replace(b"595 842]", b"595 842] /Rotate %d" % turn)
    assert [c.text for c in read(turned)] == [c.text for c in read(sample_pdf)]


def test_a_broken_page_does_not_cost_the_others(sample_pdf, monkeypatch):
    real = pdf._page_text
    calls = iter(range(99))

    def one_bad(page, visible_only):
        if next(calls) == 1:
            raise pdf.pdfium.PdfiumError("broken page")
        return real(page, visible_only)

    monkeypatch.setattr(pdf, "_page_text", one_bad)
    monkeypatch.setattr(pdf.ocr, "available", lambda: False)
    pages = extract_pages(sample_pdf, 600)
    assert len(pages) == 4 and not any(pages[1].lines) and any(pages[2].lines)


def test_letters_without_a_name_are_read_by_ocr(pdf_factory, monkeypatch):
    monkeypatch.setattr(pdf, "_page_text", lambda *_: "\ue001\ue002\ue003 " * 20)
    monkeypatch.setattr(pdf.ocr, "available", lambda: True)
    line = "Enzymes speed up chemical reactions"
    monkeypatch.setattr(pdf.ocr, "read_pages", lambda images, _: {i: [line] for i, _ in images})
    [page] = extract_pages(pdf_factory([["x"]]), 600)
    assert page.scanned and page.lines == [line]


def test_arabic_words_read_right_to_left():
    class Drawn:
        """PDFium's answer: the first word in reading order, the second as it is drawn."""

        text = "الماء سمشلا"
        left = [60, 55, 50, 45, 40, 35, 0, 5, 10, 15, 20]

        def count_chars(self) -> int:
            return len(self.text)

        def get_charbox(self, i: int) -> tuple[float, float, float, float]:
            return self.left[i], 0, self.left[i] + 5, 10

    assert pdf._right_to_left(Drawn(), Drawn.text) == "الماء الشمس"


def test_slides_keep_their_titles_and_points(pdf_factory):
    deck = [
        ["Cell Theory", "All living things are made of cells", "Cells come from cells"],
        ["The Nucleus", "Holds DNA", "Controls the cell"],
        ["Mitochondria", "Release energy", "Have two membranes"],
    ]
    chunks = read(pdf_factory(deck))
    text = "\n\n".join(c.text for c in chunks)
    assert "Mitochondria: Release energy. Have two membranes." in text
    assert "Mitochondria" in {c.name for c in extract_candidates(chunks)}


def test_a_few_words_are_enough(pdf_factory):
    chunks = read(pdf_factory([["Gravity pulls objects toward the Earth."], [""], [""]]))
    assert build_sections(chunks) and extract_candidates(chunks)


def test_a_long_book_is_read(pdf_factory):
    book = [[f"{'word ' * (i % 7 + 3)} number {i} is explained here."] for i in range(300)]
    assert len(extract_pages(pdf_factory(book), 600)) == 300


@pytest.mark.parametrize(
    ("text", "code"),
    [
        (" ".join(FRENCH), "fr"),
        (RUSSIAN, "ru"),
        (CHINESE, "zh"),
        ("النباتات تحول الطاقة الضوئية إلى طاقة كيميائية في البلاستيدات", "ar"),
        ("Die Zelle ist die kleinste Einheit des Lebens und sie hat einen Kern", "de"),
        ("La célula es la unidad más pequeña de los seres vivos y se divide en dos", "es"),
        ("The cell is the smallest unit of life, and it has a nucleus", "en"),
        ("12 44 1.5 x y z", "en"),
        ("हरे पौधे सूर्य के प्रकाश से भोजन बनाते हैं", "other"),
    ],
)
def test_language(text, code):
    assert language(text) == code


def test_prompts_ask_for_the_language_of_the_course():
    assert write_in("en") == ""  # nothing changes for English, its cached lessons stay valid
    assert "in French." in write_in("fr") and "the language of the text" in write_in("other")


def test_key_ideas_of_a_french_course(pdf_factory):
    chunks = read(pdf_factory([FRENCH]))
    found = {c.name.lower(): c for c in extract_candidates(chunks)}
    assert {"photosynthèse", "respiration cellulaire"} <= set(found)
    assert found["photosynthèse"].definition.startswith("La photosynthèse est le processus")
    assert {c.heading for c in chunks} >= {"La respiration cellulaire"}


@pytest.mark.parametrize(("text", "idea"), [(RUSSIAN, "Фотосинтез"), (CHINESE, "光合作用")])
def test_key_ideas_in_other_alphabets(text, idea):
    chunks = lesson_chunks(to_blocks([pdf.Page(1, [text])]))
    assert idea in {c.name for c in extract_candidates(chunks)}


def test_text_without_spaces_is_cut_into_passages():
    assert estimate_tokens(CHINESE) >= 40
    chunks = lesson_chunks(to_blocks([pdf.Page(1, [CHINESE * 60])]))
    assert len(chunks) > 3 and max(c.token_estimate for c in chunks) < 1000
