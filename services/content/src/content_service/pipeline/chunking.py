# ruff: noqa: RUF001 (letters of other alphabets are meant here)
"""Turn extracted lines into headings + paragraphs, then into ~400-token chunks.

Each chunk keeps its heading and page range, so later lessons can show the source beside each
generated section (spec section 9, faithfulness).
"""

import hashlib
import re
from dataclasses import dataclass, replace

from content_service.pipeline.language import language
from content_service.pipeline.pdf import Page

TARGET_TOKENS = 400
MAX_TOKENS = 550
MIN_TOKENS = 80
TOKENS_PER_WORD = 1.3


@dataclass(slots=True)
class Block:
    kind: str  # "heading" | "paragraph"
    text: str
    page: int


@dataclass(frozen=True, slots=True)
class ChunkData:
    ord: int
    heading: str | None
    text: str
    page_start: int
    page_end: int
    token_estimate: int
    chunk_hash: str


_NO_SPACES = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0eff]")  # about a token a sign


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * TOKENS_PER_WORD) + len(_NO_SPACES.findall(text)))


def chunk_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


_NUMBERED = re.compile(r"^(chapter\s+\d+|\d+(\.\d+){0,3}\.?)\s+[A-Za-z]", re.IGNORECASE)
_SMALL_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "vs",
    "with",
    "into",
    "its",
}


def is_heading(line: str, next_line: str | None) -> bool:
    text = line.strip()
    words = text.split()
    if not words or len(text) > 90 or len(words) > 12:
        return False
    if text[-1] in ".,;:!?" or text[0].islower():
        return False
    if _NUMBERED.match(text):
        return True
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 4 and all(c.isupper() for c in letters):
        return True
    content = [w for w in words if w.lower() not in _SMALL_WORDS]
    if not content or not any(c.isalpha() for c in text):
        return False
    title_ratio = sum(w[0].isupper() for w in content) / len(content)
    # A short Title Case line followed by a sentence-like line is almost always a heading.
    return (
        title_ratio >= 0.75
        and len(words) <= 8
        and (next_line is None or next_line == "" or next_line[:1].isupper())
    )


def _is_deck(pages: list[Page]) -> bool:
    """Slides: a few short lines on nearly every page."""
    filled = [[line for line in p.lines if line] for p in pages]
    filled = [lines for lines in filled if lines]
    sparse = [
        len(lines) <= 14 and sum(map(len, lines)) < 45 * len(lines) and not _is_prose(lines)
        for lines in filled
    ]
    return len(filled) >= 3 and sum(sparse) >= 0.7 * len(filled)


def _is_prose(lines: list[str]) -> bool:
    return sum(line[-1] in ".,;:" for line in lines) > len(lines) / 2


def _deck_blocks(pages: list[Page]) -> list[Block]:
    """One paragraph a slide. Its first line is the title: a heading, and the points' subject."""
    blocks: list[Block] = []
    for page in pages:
        lines = [line.lstrip("•●▪◦-–* ") for line in page.lines]
        lines = [line for line in lines if line]
        points = [line if line[-1] in ".!?:;" else line + "." for line in lines]
        if len(lines) > 1 and len(lines[0]) <= 80:
            blocks.append(Block("heading", lines[0], page.number))
            points = [f"{lines[0].rstrip(':')}: {points[1]}", *points[2:]]
        if points:
            blocks.append(Block("paragraph", " ".join(points), page.number))
    return blocks


def _stands_alone(line: str, next_line: str | None) -> bool:
    """A heading in a language that does not capitalise titles: short, above a long line."""
    return (
        1 < len(line) <= 60
        and len(line.split()) <= 8
        and line[-1] not in ".,;:!?؟。，、"
        and not line[0].islower()
        and bool(next_line)
        and len(next_line or "") > 2 * len(line)
    )


def to_blocks(pages: list[Page]) -> list[Block]:
    if _is_deck(pages):
        return _deck_blocks(pages)
    abroad = language(" ".join(line for p in pages[:40] for line in p.lines)) != "en"
    blocks: list[Block] = []
    para: list[str] = []
    para_page = 1

    def flush() -> None:
        nonlocal para
        if para:
            blocks.append(Block("paragraph", " ".join(para), para_page))
            para = []

    for page in pages:
        lines = page.lines
        for i, line in enumerate(lines):
            if not line:
                flush()
                continue
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            title = is_heading(line, nxt) or (abroad and _stands_alone(line, nxt))
            if title and (not para or para[-1][-1:] in ".:?!؟。"):
                flush()
                blocks.append(Block("heading", line, page.number))
                continue
            if not para:
                para_page = page.number
            if para and para[-1].endswith("-") and line[:1].islower():
                para[-1] = para[-1][:-1] + line  # join a word hyphenated across lines
            else:
                para.append(line)
            # A short line ending a sentence usually closes the paragraph.
            if line[-1:] in ".?!" and len(line) < 55:
                flush()
        # Paragraphs may continue on the next page: only flush if the page ends a sentence.
        if para and para[-1][-1:] in ".?!":
            flush()
    flush()
    return blocks


# A sentence starts with a capital, or a letter of a script without capitals.
_SENTENCE_END = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z(\"'«“]|[^\W\d_a-zß-ÿа-я])|(?<=[؟۔।])\s+|(?<=[。！？])\s*"
)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def build_chunks(blocks: list[Block]) -> list[ChunkData]:
    chunks: list[ChunkData] = []
    heading: str | None = None
    parts: list[str] = []
    pages: list[int] = []
    tokens = 0

    def emit() -> None:
        nonlocal parts, pages, tokens
        if not parts:
            return
        text = "\n\n".join(parts)
        chunks.append(
            ChunkData(
                ord=len(chunks),
                heading=heading,
                text=text,
                page_start=min(pages),
                page_end=max(pages),
                token_estimate=estimate_tokens(text),
                chunk_hash=chunk_hash(text),
            )
        )
        parts, pages, tokens = [], [], 0

    for block in blocks:
        if block.kind == "heading":
            # A new section starts a new chunk unless the current one is still tiny.
            if tokens >= MIN_TOKENS:
                emit()
            heading = block.text
            continue
        size = estimate_tokens(block.text)
        pieces = _split_long(block.text) if size > MAX_TOKENS else [block.text]
        for piece in pieces:
            piece_tokens = estimate_tokens(piece)
            if tokens and tokens + piece_tokens > MAX_TOKENS:
                emit()
            parts.append(piece)
            pages.append(block.page)
            tokens += piece_tokens
            if tokens >= TARGET_TOKENS:
                emit()
    emit()
    return chunks


def _split_long(text: str) -> list[str]:
    out: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in split_sentences(text):
        n = estimate_tokens(sentence)
        if current and size + n > TARGET_TOKENS:
            out.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += n
    if current:
        out.append(" ".join(current))
    return out


_LEADER = re.compile(r"(?:\.\s?){5,}")


def _is_contents_page(text: str) -> bool:
    """Tables of contents and indexes: a good part of the text is dot leaders."""
    return sum(len(m) for m in _LEADER.findall(text)) > 0.2 * len(text)


def lesson_chunks(blocks: list[Block]) -> list[ChunkData]:
    """The chunks worth teaching: no contents pages, nothing far over the size limit.

    Kept apart from ``build_chunks``, whose hashes identify the labelled training passages.
    """
    out: list[ChunkData] = []
    for chunk in build_chunks(blocks):
        if _is_contents_page(chunk.text):
            continue
        for text in (
            _split_words(chunk.text) if chunk.token_estimate > 2 * MAX_TOKENS else [chunk.text]
        ):
            out.append(
                replace(
                    chunk,
                    ord=len(out),
                    text=text,
                    token_estimate=estimate_tokens(text),
                    chunk_hash=chunk_hash(text),
                )
            )
    return out or build_chunks(blocks)


def _split_words(text: str) -> list[str]:
    """Text without sentences (lists, tables) is cut between words."""
    if len(_NO_SPACES.findall(text)) > len(text) // 2:
        return [text[i : i + TARGET_TOKENS] for i in range(0, len(text), TARGET_TOKENS)]
    words = text.split()
    step = max(1, len(words) * TARGET_TOKENS // max(1, estimate_tokens(text)))
    return [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
