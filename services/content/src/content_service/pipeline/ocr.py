"""Text of scanned pages, read by the Tesseract program installed in the image (Apache 2.0).

One process per page, a few pages at once. The image goes in through stdin and the words come back
with a confidence each, so smudges and pictures do not end up in a lesson as gibberish.
"""

import logging
import os
import shutil
import subprocess
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

log = logging.getLogger(__name__)

DPI = 200
MAX_SIDE = 3400  # pixels: a poster-sized page must not exhaust the worker's memory
PARALLEL = 4
TIMEOUT_SECONDS = 40
MIN_WORD_CONFIDENCE = 30.0
MIN_PAGE_CONFIDENCE = 55.0  # under this the page is a picture, handwriting or a bad photo
MIN_PARAGRAPH = 4  # characters
PGM = tuple[int, bytes]  # (page index, grey image)


def available() -> bool:
    return shutil.which("tesseract") is not None


def read_pages(images: Iterable[PGM], language: str = "eng") -> dict[int, list[str]]:
    """Lines of each page, a blank line between paragraphs. Images are taken a few at a time:
    all pages of a long scan together would not fit in memory."""
    found: dict[int, list[str]] = {}
    images = iter(images)
    with ThreadPoolExecutor(PARALLEL) as pool:
        while batch := list(islice(images, PARALLEL)):
            lines = pool.map(lambda image: _read(image[1], language), batch)
            found.update(zip((index for index, _ in batch), lines, strict=True))
    return found


def _read(image: bytes, language: str) -> list[str]:
    command = ["tesseract", "stdin", "stdout", "-l", language, "--dpi", str(DPI), "--psm", "1"]
    try:
        done = subprocess.run(  # noqa: S603 (fixed command, the document only reaches stdin)
            [*command, "tsv"],
            input=image,
            capture_output=True,
            timeout=TIMEOUT_SECONDS,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            check=True,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("a page could not be read by OCR", extra={"error": str(exc)[:200]})
        return []
    return parse_tsv(done.stdout.decode("utf-8", "replace"))


def parse_tsv(tsv: str) -> list[str]:
    """Columns: level page block par line word left top width height conf text."""
    words: list[tuple[tuple[str, str], str, str]] = []  # (paragraph, line, word)
    confidences: list[float] = []
    for row in tsv.splitlines()[1:]:
        cells = row.split("\t")
        if len(cells) < 12 or cells[0] != "5" or not cells[11].strip():
            continue
        confidence = float(cells[10])
        confidences.append(confidence)
        if confidence >= MIN_WORD_CONFIDENCE:
            words.append(((cells[2], cells[3]), cells[4], cells[11].strip()))
    if not words or sum(confidences) / len(confidences) < MIN_PAGE_CONFIDENCE:
        return []
    paragraphs: dict[tuple[str, str], dict[str, list[str]]] = {}
    for paragraph, line, word in words:
        paragraphs.setdefault(paragraph, {}).setdefault(line, []).append(word)
    lines: list[str] = []
    for content in paragraphs.values():
        text = [" ".join(line) for line in content.values()]
        if len(text) == 1 and len(text[0]) < MIN_PARAGRAPH:
            continue  # a mark, a page number or a torn word: it would pass for a heading
        lines += [*text, ""]
    return lines[:-1]
