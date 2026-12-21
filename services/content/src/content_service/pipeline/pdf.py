"""PDF text extraction with pypdfium2 (BSD/Apache; PyMuPDF is AGPL and the repo is MIT).

Runs only in the worker, never in the request path (spec section 5).
"""

import re
from collections import Counter
from dataclasses import dataclass

import pypdfium2 as pdfium

PDF_MAGIC = b"%PDF-"


class PdfRejected(Exception):
    """The PDF cannot be processed (not retryable): too many pages, encrypted, no text layer."""


@dataclass(frozen=True, slots=True)
class Page:
    number: int  # 1-based
    lines: list[str]


def looks_like_pdf(head: bytes) -> bool:
    # The header may follow a few junk bytes; the spec allows it within the first 1024.
    return PDF_MAGIC in head[:1024]


def extract_pages(data: bytes, max_pages: int) -> list[Page]:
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
        pages = []
        for index in range(count):
            page = doc[index]
            textpage = page.get_textpage()
            try:
                text = textpage.get_text_range()
            finally:
                textpage.close()
                page.close()
            # pdfium rejoins words split at a line break, leaving U+FFFE where the hyphen was;
            # soft hyphens (U+00AD) are invisible too. Drop both (and a line break after them).
            text = re.sub(r"[\ufffe\u00ad](?:\r\n|\r|\n)?", "", text)
            lines = [line.strip() for line in re.split(r"\r\n|\r|\n", text)]
            pages.append(Page(index + 1, lines))
    finally:
        doc.close()

    pages = strip_running_lines(pages)
    words = sum(len(line.split()) for page in pages for line in page.lines)
    if words < 5 * len(pages):  # under 5 words a page on average: image-only pages
        raise PdfRejected("the PDF has no text layer (scanned pages need OCR, not supported)")
    return pages


_DIGITS = re.compile(r"\d+")


def strip_running_lines(pages: list[Page]) -> list[Page]:
    """Drop running headers/footers and page numbers: lines repeated on most pages."""
    if len(pages) < 4:
        return [
            Page(p.number, [line for line in p.lines if not _is_page_number(line)]) for p in pages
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
        cleaned.append(Page(page.number, lines))
    return cleaned


def _is_page_number(line: str) -> bool:
    return bool(re.fullmatch(r"(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?", line.strip().lower()))
