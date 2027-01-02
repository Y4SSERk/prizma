"""PDF text extraction with pypdfium2 (BSD/Apache; PyMuPDF is AGPL and the repo is MIT).

Runs only in the worker, never in the request path (spec section 5).
"""

import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median

import pypdfium2 as pdfium

from content_service.pipeline import ocr

# PDFium is not thread-safe, and the worker runs two jobs at once.
_PDFIUM = threading.Lock()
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
    with _PDFIUM:
        doc = _open(data)
    try:
        count = len(doc)
        if count == 0:
            raise PdfRejected("the PDF has no pages")
        if count > max_pages:
            raise PdfRejected(
                f"the PDF has {count} pages; the limit is {max_pages}. Split it into parts and "
                "upload each one"
            )
        pages, scanned = [], []
        for index in range(count):
            with _PDFIUM:
                text, drawn = _read_page(doc, index, visible_only)
            if drawn and (word_count(text) < MIN_WORDS or _garbled(text)):
                scanned.append(index)
            # Postgres refuses NUL, and half a surrogate pair cannot be stored either.
            text = re.sub(r"[\x00\ud800-\udfff]", "", text)
            # pdfium rejoins words split at a line break, leaving U+FFFE where the hyphen was;
            # soft hyphens (U+00AD) are invisible too. Drop both (and a line break after them).
            text = re.sub(r"[\ufffe\u00ad](?:\r\n|\r|\n)?", "", text)
            lines = [line.strip() for line in re.split(r"\r\n|\r|\n", text)]
            pages.append(Page(index + 1, lines))
        if scanned and ocr.available():
            images = ((index, _grey_image(doc, index)) for index in scanned)
            for index, lines in ocr.read_pages(images, ocr_language).items():
                if lines or _garbled(" ".join(pages[index].lines)):
                    pages[index] = Page(index + 1, lines, scanned=True)
    finally:
        with _PDFIUM:
            doc.close()

    pages = strip_running_lines(strip_scanned_edges(pages))
    if sum(word_count(line) for page in pages for line in page.lines) < MIN_WORDS:
        raise PdfRejected("no readable text was found, even by reading the pages as images")
    return pages


def _open(data: bytes) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        if "password" in str(exc).lower():
            raise PdfRejected(
                "it is locked with a password. Save a copy without the password and upload that"
            ) from None
        raise PdfRejected(
            "the file is damaged or incomplete. Open it, print it to a new PDF and upload that"
        ) from None


def _read_page(doc: pdfium.PdfDocument, index: int, visible_only: bool) -> tuple[str, bool]:
    """The page's text, and whether anything is drawn on it. One broken page is not worth the
    whole document: it counts as empty."""
    try:
        page = doc[index]
    except pdfium.PdfiumError:
        return "", False
    try:
        return _page_text(page, visible_only), next(page.get_objects(), None) is not None
    except pdfium.PdfiumError:
        return "", True
    finally:
        page.close()


_NO_SPACES = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0eff]")  # Chinese, Japanese, Thai


def word_count(text: str) -> int:
    return len(text.split()) + len(_NO_SPACES.findall(text)) // 2


def _garbled(text: str) -> bool:
    """Some fonts do not say which letters their shapes are: the text layer is then noise, while
    the page itself looks fine."""
    signs = [c for c in text if not c.isspace()]
    bad = sum(c == "\ufffd" or unicodedata.category(c) in ("Co", "Cn", "Cc") for c in signs)
    return len(signs) > 20 and bad > 0.3 * len(signs)


_RTL = re.compile(r"[\u0590-\u06ff\u0750-\u077f\ufb1d-\ufdff\ufe70-\ufefc]+")


def _right_to_left(textpage: pdfium.PdfTextPage, text: str) -> str:
    """Arabic and Hebrew words in reading order. PDFium returns some of them in the order they are
    drawn; a word is the wrong way round when its first letter is left of its last."""
    if textpage.count_chars() != len(text):
        return text

    def turn(word: re.Match[str]) -> str:
        first, last = (textpage.get_charbox(i)[0] for i in (word.start(), word.end() - 1))
        return word[0][::-1] if first < last else word[0]

    return _RTL.sub(turn, text)


def _turned_text(textpage: pdfium.PdfTextPage) -> str:
    """The text of a page that is stored turned, line by line.

    PDFium finds the lines of upright text only; here they come from where the letters are, along
    the direction in which most of them follow each other.
    """
    text = textpage.get_text_range()
    if textpage.count_chars() != len(text):
        return text
    letters = []  # (sign, space before it, centre x, centre y, size)
    space = False
    for i, sign in enumerate(text):
        if sign.isspace():
            space = True
            continue
        left, bottom, right, top = textpage.get_charbox(i)
        letters.append(
            (sign, space, (left + right) / 2, (bottom + top) / 2, max(right - left, top - bottom))
        )
        space = False
    if len(letters) < 2:
        return text
    votes: Counter[tuple[int, int]] = Counter()
    for (_, _, x, y, _), (_, _, x2, y2, _) in pairwise(letters):
        dx, dy = x2 - x, y2 - y
        votes[((dx > 0) - (dx < 0), 0) if abs(dx) > abs(dy) else (0, (dy > 0) - (dy < 0))] += 1
    (ux, uy), _ = votes.most_common(1)[0]
    size = median(s for *_, s in letters)
    lines: list[tuple[float, str]] = []  # (height on the upright page, text)
    along = height = None
    for sign, gap, x, y, _ in letters:
        a, h = x * ux + y * uy, y * ux - x * uy
        if height is None or abs(h - height) > 1.2 * size or a < along - size:
            lines.append((h, sign))
        else:
            far = gap or a - along > 2 * size
            lines[-1] = (lines[-1][0], lines[-1][1] + (" " if far else "") + sign)
        along, height = a, h
    climbs = sum(b[0] > a[0] for a, b in pairwise(lines))
    if climbs > len(lines) / 2:  # from the bottom up
        lines.reverse()
    return "\n".join(line for _, line in lines)


def _page_text(page: pdfium.PdfPage, visible_only: bool) -> str:
    textpage = page.get_textpage()
    try:
        if page.get_rotation():
            return _turned_text(textpage)
        text = textpage.get_text_range()
        if _RTL.search(text):
            return _right_to_left(textpage, text)
        if visible_only:
            visible = textpage.get_text_bounded(*page.get_cropbox())
            if len(text.split()) - len(visible.split()) > HIDDEN_WORDS:
                return visible
        return text
    finally:
        textpage.close()


def _grey_image(doc: pdfium.PdfDocument, index: int) -> bytes:
    """The page as a PGM image, the simplest format Tesseract reads."""
    with _PDFIUM:
        return _render(doc, index)


def _render(doc: pdfium.PdfDocument, index: int) -> bytes:
    page = doc[index]
    try:
        scale = min(ocr.DPI / 72, ocr.MAX_SIDE / max(*page.get_size(), 1))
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
