"""PDF text extraction with pypdfium2 (BSD/Apache; PyMuPDF is AGPL and the repo is MIT).

Runs only in the worker, never in the request path (spec section 5).
"""

import re
from collections import Counter
from dataclasses import dataclass, replace

import pypdfium2 as pdfium

from content_service.pipeline import ocr

PDF_MAGIC = b"%PDF-"
MIN_WORDS = 5  # a page with fewer has no text layer worth the name
HIDDEN_WORDS = 5  # fewer words outside the page are page marks, not worth a second reading


class PdfRejected(Exception):
    """The PDF cannot be processed (not retryable): too many pages, encrypted, no readable text."""


@dataclass(frozen=True, slots=True)
class Page:
    number: int  # 1-based
    lines: list[str]
    scanned: bool = False  # read by OCR


def looks_like_pdf(head: bytes) -> bool:
    # The header may follow a few junk bytes; the spec allows it within the first 1024.
    return PDF_MAGIC in head[:1024]


def extract_pages(
    data: bytes, max_pages: int, *, visible_only: bool = True, ocr_language: str = "eng"
) -> list[Page]:
    """Lines of every page. Pages without text are read by OCR. ``visible_only`` drops text that
    lies outside the page (left over from the print layout), which a reader never sees."""
    try:
        doc = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise PdfRejected(f"unreadable or encrypted PDF ({exc})") from None
    try:
        count = len(doc)
        if count == 0:
            raise PdfRejected("the PDF has no pages")
        if count > max_pages:
            raise PdfRejected(f"the PDF has {count} pages; the limit is {max_pages}")
        pages, scanned = [], []
        for index in range(count):
            page = doc[index]
            try:
                text = _page_text(page, visible_only)
                if len(text.split()) < MIN_WORDS and next(page.get_objects(), None) is not None:
                    scanned.append(index)
            finally:
                page.close()
            # pdfium rejoins words split at a line break, leaving U+FFFE where the hyphen was;
            # soft hyphens (U+00AD) are invisible too. Drop both (and a line break after them).
            text = re.sub(r"[\ufffe\u00ad](?:\r\n|\r|\n)?", "", text)
            lines = [line.strip() for line in re.split(r"\r\n|\r|\n", text)]
            pages.append(Page(index + 1, lines))
        if scanned and ocr.available():
            images = ((index, _grey_image(doc, index)) for index in scanned)
            for index, lines in ocr.read_pages(images, ocr_language).items():
                if lines:
                    pages[index] = Page(index + 1, lines, scanned=True)
    finally:
        doc.close()

    pages = strip_running_lines(strip_scanned_edges(pages))
    words = sum(len(line.split()) for page in pages for line in page.lines)
    if words < MIN_WORDS * len(pages):
        raise PdfRejected("no readable text was found, even by reading the pages as images")
    return pages


def _page_text(page: pdfium.PdfPage, visible_only: bool) -> str:
    textpage = page.get_textpage()
    try:
        text = textpage.get_text_range()
        if visible_only:
            visible = textpage.get_text_bounded(*page.get_cropbox())
            if len(text.split()) - len(visible.split()) > HIDDEN_WORDS:
                return visible
        return text
    finally:
        textpage.close()


def _grey_image(doc: pdfium.PdfDocument, index: int) -> bytes:
    """The page as a PGM image, the simplest format Tesseract reads."""
    page = doc[index]
    try:
        scale = min(ocr.DPI / 72, ocr.MAX_SIDE / max(page.get_size()))
        bitmap = page.render(scale=scale, grayscale=True)
        try:
            raw, stride, width = bytes(bitmap.buffer), bitmap.stride, bitmap.width
            rows = (raw[y * stride : y * stride + width] for y in range(bitmap.height))
            return b"P5 %d %d 255\n" % (width, bitmap.height) + b"".join(rows)
        finally:
            bitmap.close()
    finally:
        page.close()


_DIGITS = re.compile(r"\d+")


def strip_running_lines(pages: list[Page]) -> list[Page]:
    """Drop running headers/footers and page numbers: lines repeated on most pages."""
    if len(pages) < 4:
        return [
            replace(p, lines=[line for line in p.lines if not _is_page_number(line)]) for p in pages
        ]
    counts: Counter[str] = Counter()
    for page in pages:
        # Count each normalized line once per page, only near the top or bottom.
        edges = page.lines[:3] + page.lines[-3:]
        counts.update({_DIGITS.sub("#", line.lower()) for line in edges if line})
    threshold = max(3, int(len(pages) * 0.5))
    running = {line for line, n in counts.items() if n >= threshold}
    cleaned = []
    for page in pages:
        lines = [
            line
            for i, line in enumerate(page.lines)
            if not _is_page_number(line)
            and not (
                (i < 3 or i >= len(page.lines) - 3) and _DIGITS.sub("#", line.lower()) in running
            )
        ]
        cleaned.append(replace(page, lines=lines))
    return cleaned


EDGE_LINES = 4  # two miss footers that OCR split over several lines
_WORD = re.compile(r"[a-z]{2,}")
_FUNCTION_WORDS = frozenset(
    re.findall(
        r"[a-z]+",
        "an and are as at be by for from in into is it its of on or that the this to was with",
    )
)


def _alike(a: set[str], b: set[str]) -> bool:
    shared = a & b
    return 4 * len(shared) >= len(a) + len(b) and len(shared) > 1 and bool(shared - _FUNCTION_WORDS)


def strip_scanned_edges(pages: list[Page]) -> list[Page]:
    """Running headers and footers of scanned pages. OCR reads the same footer a little differently
    each time, so lines are compared by their words; text layers need no such tolerance."""
    edges: dict[int, dict[int, set[str]]] = {}
    for index, page in enumerate(pages):
        if page.scanned:
            filled = [i for i, line in enumerate(page.lines) if line]
            near = {*filled[:EDGE_LINES], *filled[-EDGE_LINES:]}
            edges[index] = {i: set(_WORD.findall(page.lines[i].lower())) for i in near}
    threshold = max(3, len(edges) * 0.5)

    def running(words: set[str]) -> bool:
        return sum(any(_alike(words, w) for w in page.values()) for page in edges.values()) >= (
            threshold
        )

    cleaned = list(pages)
    for index, lines in edges.items():
        drop = {i for i, words in lines.items() if running(words)}
        kept = [line for i, line in enumerate(pages[index].lines) if i not in drop]
        cleaned[index] = replace(pages[index], lines=kept)
    return cleaned


def _is_page_number(line: str) -> bool:
    return bool(re.fullmatch(r"(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?", line.strip().lower()))
