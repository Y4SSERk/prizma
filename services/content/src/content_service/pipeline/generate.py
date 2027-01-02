"""Format generation (spec F09): 1 generator, 9 intelligence configs, few-shot, JSON schema.

A lesson is cut into sections (consecutive chunks under one heading). For each section, one call
produces every missing (intelligence, level) format at once, so the source text is sent once and a
30-page lesson stays within the free tier's request budget. Every format is cached by
(section text, intelligence, level, prompt version); a re-upload costs no tokens.

The prompt is ordered for provider prefix caching: rules, level definitions and the lesson's
intelligence configs with their examples come first and are identical for every section of a
course; the course concepts, the section text and the requested pairs come last.
"""

import asyncio
import importlib.resources
import json
import logging
import operator
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, ConfigDict, Field

from content_service.cache import Cache, FormatRow, format_key, sha256_hex
from content_service.inference import InferenceUnavailable
from content_service.pipeline import draft, faithfulness
from content_service.pipeline.language import language, write_in
from content_service.pipeline.llm import LLMCall, LLMClient, LLMUnavailable, background
from content_service.pipeline.refine import content_words
from content_service.pipeline.routing import INTELLIGENCES

log = logging.getLogger(__name__)

LEVELS: tuple[str, ...] = ("data", "information", "knowledge", "wisdom")
BLOCK_KINDS: tuple[str, ...] = (
    "paragraph",
    "bullets",
    "steps",
    "table",
    "diagram",
    "dialogue",
    "mnemonic",
    "activity",
    "question",
    "analogy",
)
# Each section costs one LLM call, whose fixed part is about as long as a short section. Long PDFs
# get longer sections: about 10 calls whatever the length, to stay near 35K tokens a lesson.
SECTION_MIN_TOKENS = 250
SECTION_MERGE_LIMIT = 1400
SECTIONS_PER_LESSON = 10
SECTION_MAX_TOKENS = 1800
MAX_TOKENS_PER_FORMAT = 500  # output budget per format; observed ~150-250 + low reasoning
HOSTED = {"primary", "secondary"}
# A format under these teaches too little and is written once more, unless the section itself is
# only a few lines. The prompt asks for 100; a retry costs as much as the first try, so only the
# clearly empty ones get it.
THIN_WORDS = 40
SHORT_SECTION_WORDS = 150


# --- prompts -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Prompts:
    system: str
    levels: dict[str, str]
    blocks: dict[str, str]
    intelligences: dict[str, dict[str, Any]]
    version: str

    def system_for(self, intelligences: Sequence[str]) -> str:
        levels = "\n".join(f"- {self.levels[name]}" for name in LEVELS)
        parts = []
        for name in intelligences:
            cfg = self.intelligences[name]
            parts.append(
                f"## {name}: {cfg['label']}\n"
                f"Approach: {cfg['approach']}\n"
                f"Allowed blocks: {', '.join(cfg['blocks'])}"
            )
        examples = []
        for name in intelligences:
            for level, example in self.intelligences[name]["examples"].items():
                sample = {"intelligence": name, "level": level, **example}
                examples.append(json.dumps(sample, ensure_ascii=False))
        used = {kind for name in intelligences for kind in self.intelligences[name]["blocks"]}
        kinds = "\n".join(f"- {self.blocks[kind]}" for kind in BLOCK_KINDS if kind in used)
        system = self.system.replace("{levels}", levels).replace("{kinds}", kinds)
        system = system.replace("{intelligences}", "\n\n".join(parts))
        return system + "\n" + "\n".join(examples)


def load_prompts() -> Prompts:
    root = importlib.resources.files("content_service.prompts")
    system = (root / "system.md").read_text(encoding="utf-8")
    levels_raw = (root / "levels.json").read_text(encoding="utf-8")
    intel_raw = (root / "intelligences.json").read_text(encoding="utf-8")
    blocks_raw = (root / "blocks.json").read_text(encoding="utf-8")
    intelligences = json.loads(intel_raw)
    if set(intelligences) != set(INTELLIGENCES):
        raise RuntimeError("intelligences.json must configure exactly the 9 intelligences")
    # Any prompt edit changes the version, so stale cached formats are never served.
    version = sha256_hex(system, levels_raw, blocks_raw, intel_raw, str(MAX_TOKENS_PER_FORMAT))[:12]
    return Prompts(system, json.loads(levels_raw), json.loads(blocks_raw), intelligences, version)


PROMPTS = load_prompts()


def response_schema() -> dict[str, Any]:
    block = {
        "type": "object",
        "additionalProperties": False,
        "required": ["kind", "heading", "text", "items"],
        "properties": {
            "kind": {"type": "string", "enum": list(BLOCK_KINDS)},
            "heading": {"type": "string"},
            "text": {"type": "string"},
            "items": {"type": "array", "items": {"type": "string"}},
        },
    }
    fmt = {
        "type": "object",
        "additionalProperties": False,
        "required": ["intelligence", "level", "title", "blocks", "source_chunks"],
        "properties": {
            "intelligence": {"type": "string", "enum": list(INTELLIGENCES)},
            "level": {"type": "string", "enum": list(LEVELS)},
            "title": {"type": "string"},
            "blocks": {"type": "array", "items": block},
            "source_chunks": {"type": "array", "items": {"type": "integer"}},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["formats"],
        "properties": {"formats": {"type": "array", "items": fmt}},
    }


RESPONSE_SCHEMA = response_schema()


# --- sections ----------------------------------------------------------------------------------


class ChunkLike(Protocol):
    ord: int
    heading: str | None
    text: str
    page_start: int
    page_end: int
    token_estimate: int
    chunk_hash: str


@dataclass(slots=True)
class SectionInput:
    ord: int
    heading: str | None
    chunks: list[tuple[int, str]]  # (chunk ord, text)
    page_start: int
    page_end: int
    token_estimate: int
    text_hash: str
    urgent: bool = False  # a learner is waiting for it: never queue behind the others
    focus: str = ""  # explain only this concept, from the chunks given (remediation)

    @property
    def chunk_ords(self) -> list[int]:
        return [o for o, _ in self.chunks]


def focused_key(section: SectionInput, intelligence: str, level: str, version: str) -> str:
    """A page about one concept is not the section's page: same text, another key. The row keeps
    the section's hash, so both are erased together."""
    about = f"{section.text_hash}|{section.focus.casefold()}" if section.focus else None
    return format_key(about or section.text_hash, intelligence, level, version)


def build_sections(chunks: Sequence[ChunkLike]) -> list[SectionInput]:
    """Group consecutive chunks: a new heading starts a section unless the current one is still
    small for this PDF; a section never grows past SECTION_MAX_TOKENS."""
    share = sum(c.token_estimate for c in chunks) // SECTIONS_PER_LESSON
    small = min(max(SECTION_MIN_TOKENS, share), SECTION_MERGE_LIMIT)
    groups: list[list[ChunkLike]] = []
    for chunk in sorted(chunks, key=lambda c: c.ord):
        if groups:
            current = groups[-1]
            size = sum(c.token_estimate for c in current)
            new_heading = chunk.heading != current[-1].heading
            too_big = size + chunk.token_estimate > SECTION_MAX_TOKENS
            if not too_big and not (new_heading and size >= small):
                current.append(chunk)
                continue
        groups.append([chunk])
    return [
        SectionInput(
            ord=i,
            heading=next((c.heading for c in group if c.heading), None),
            chunks=[(c.ord, c.text) for c in group],
            page_start=min(c.page_start for c in group),
            page_end=max(c.page_end for c in group),
            token_estimate=sum(c.token_estimate for c in group),
            text_hash=sha256_hex(*(c.chunk_hash for c in group)),
        )
        for i, group in enumerate(groups)
    ]


# --- validation --------------------------------------------------------------------------------


class _Block(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: str
    heading: str = ""
    text: str = ""
    items: list[str] = Field(default_factory=list)


class _Format(BaseModel):
    model_config = ConfigDict(extra="ignore")

    intelligence: str
    level: str
    title: str = ""
    blocks: list[_Block] = Field(default_factory=list)
    source_chunks: list[int] = Field(default_factory=list)


class _Response(BaseModel):
    formats: list[_Format]


MERMAID_START = re.compile(r"^(flowchart|graph)\s+(TD|TB|LR|BT|RL)\b|^mindmap\b")
# Directives, links and markup a renderer could execute: never let them through.
MERMAID_FORBIDDEN = re.compile(r"click\s|%%\{|<|javascript:|href|callback|\bcall\s", re.I)


def valid_mermaid(code: str) -> bool:
    lines = [line for line in code.strip().splitlines() if line.strip()]
    return (
        0 < len(lines) <= 40
        and len(code) <= 1500
        and bool(MERMAID_START.match(lines[0].strip()))
        and not MERMAID_FORBIDDEN.search(code)
    )


def clean_format(fmt: _Format, allowed: Sequence[str], chunk_ords: Sequence[int]) -> dict | None:
    """Return a safe, bounded format dict, or None when nothing usable is left."""
    blocks = []
    for block in fmt.blocks[:6]:
        if block.kind not in allowed:
            continue
        text = block.text.strip()[:1200]
        items = [" ".join(i.split())[:300] for i in block.items if i.strip()][:12]
        heading = " ".join(block.heading.split())[:120]
        if block.kind == "diagram":
            if not valid_mermaid(text):
                continue
        elif block.kind in ("paragraph", "mnemonic", "analogy"):
            if not text:
                continue
            if block.kind != "mnemonic":
                text = " ".join(text.split())
        elif block.kind == "table":
            if len(items) < 2 or not all("|" in row for row in items):
                continue
        elif not items:
            continue
        blocks.append({"kind": block.kind, "heading": heading, "text": text, "items": items})
    if not blocks:
        return None
    sources = sorted({c for c in fmt.source_chunks if c in set(chunk_ords)}) or list(chunk_ords)
    title = " ".join(fmt.title.split())[:120] or "Untitled"
    return {
        "title": title,
        "blocks": blocks,
        "source_chunks": sources,
        # Positions in the section: still right when another course reuses the format.
        "source_index": [i for i, c in enumerate(chunk_ords) if c in sources],
    }


def format_text(content: dict[str, Any]) -> str:
    parts = [content.get("title", "")]
    for block in content.get("blocks", []):
        if block["kind"] == "diagram":
            parts.extend(re.findall(r'"([^"]+)"', block["text"]))
        else:
            parts += [block["heading"], block["text"], *block["items"]]
    return " ".join(p for p in parts if p)


def is_thin(content: dict[str, Any], source: str) -> bool:
    if len(source.split()) < SHORT_SECTION_WORDS:
        return False
    return len(format_text(content).split()) < THIN_WORDS


def grounding(content: dict[str, Any], source: str, concepts: Sequence[str]) -> float:
    """Share of the format's content words found in the section or the course concepts.
    A cheap signal beside the NLI check; creative formats (dialogue names) score lower."""
    words = content_words(format_text(content))
    if not words:
        return 0.0
    known = content_words(source + " " + " ".join(concepts))
    return round(len(words & known) / len(words), 3)


# --- generator ---------------------------------------------------------------------------------

Pair = tuple[str, str]  # (intelligence, level)


@dataclass(slots=True)
class SectionResult:
    section_ord: int
    cached: int = 0
    generated: int = 0
    missing: list[Pair] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    grounding: list[float] = field(default_factory=list)
    checked: int = 0  # formats that went through the faithfulness check
    regenerated: int = 0
    thin: int = 0  # of the first drafts
    flagged: int = 0
    seconds: float = 0.0
    drafted: int = 0  # by the local model, for now
    error: str | None = None
    retry_after: float | None = None


class FormatGenerator:
    def __init__(
        self,
        llm: LLMClient | None,
        cache: Cache,
        *,
        prompts: Prompts = PROMPTS,
        concurrency: int = 2,
        max_wait: float = 65.0,
        nli: faithfulness.Nli | None = None,
        drafts: bool = False,
    ) -> None:
        self.llm = llm
        self.cache = cache
        self.prompts = prompts
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.max_wait = max_wait
        self.nli = nli
        self.drafts = drafts  # let the local model write while the hosted ones cannot

    def key(self, section: SectionInput, pair: Pair) -> str:
        return focused_key(section, *pair, self.prompts.version)

    async def ensure_section(
        self,
        section: SectionInput,
        intelligences: Sequence[str],
        levels: Sequence[str],
        concepts: Sequence[str],
    ) -> SectionResult:
        start = time.perf_counter()
        result = SectionResult(section.ord)
        pairs = [(i, lv) for lv in levels for i in intelligences]
        keys = {pair: self.key(section, pair) for pair in pairs}
        cached = await self.cache.get_formats(list(keys.values()))
        todo = [pair for pair in pairs if keys[pair] not in cached]
        result.cached = len(pairs) - len(todo)
        if todo and self.llm is None:
            result.missing, result.error = todo, "no LLM configured"
        elif todo:
            args = (section, intelligences, todo, concepts, keys, result)
            if section.urgent:
                await self._generate(*args)
            else:
                async with self.semaphore:
                    token = background.set(True)
                    try:
                        await self._generate(*args)
                    finally:
                        background.reset(token)
        if result.missing and self.drafts:
            await self._draft(section, keys, result)
        result.seconds = round(time.perf_counter() - start, 2)
        return result

    async def _generate(
        self,
        section: SectionInput,
        intelligences: Sequence[str],
        todo: list[Pair],
        concepts: Sequence[str],
        keys: dict[Pair, str],
        result: SectionResult,
    ) -> None:
        system = self.prompts.system_for(intelligences)
        batches = [todo]
        attempt = 0
        while batches and attempt < 4:
            attempt += 1
            batch = batches.pop(0)
            try:
                rows, call = await self._call(section, system, batch, concepts, keys)
            except LLMUnavailable as exc:
                if exc.truncated and len(batch) > 1:  # too much output at once: split in two
                    half = len(batch) // 2
                    batches[:0] = [batch[:half], batch[half:]]
                    continue
                result.missing += batch
                result.error, result.retry_after = str(exc)[:500], exc.retry_after
                continue
            result.calls.append(asdict(call))
            source = " ".join(text for _, text in section.chunks)
            rows = await self._verify(section, system, rows, concepts, keys, result, source)
            await self.cache.put_formats(rows)
            result.grounding += [grounding(r.content, source, concepts) for r in rows]
            result.generated += len(rows)
            done = {(r.intelligence, r.dikw_level) for r in rows}
            if left := [p for p in batch if p not in done]:
                if attempt == 1:
                    batches.append(left)  # one more try for formats that failed validation
                else:
                    result.missing += left
        for batch in batches:
            result.missing += batch

    def _checker(self, source: str) -> faithfulness.Nli | None:
        """Drafts of a small model are always checked, by their words when not in English."""
        return self.nli if language(source) == "en" else faithfulness.WordsOnly()

    async def _draft(
        self, section: SectionInput, keys: dict[Pair, str], result: SectionResult
    ) -> None:
        """What the hosted models cannot write for a while, by the local one. The formats stay
        missing, so that the job comes back for them, unless there is no hosted model at all."""
        if self.llm is None or not self.llm.can_reach(draft.LOCAL):
            return
        hosted = self.llm.can_reach(HOSTED)
        if hosted and not draft.worth_it(result.retry_after):
            return
        there = await self.cache.get_drafts([keys[p] for p in result.missing]) if hosted else set()
        source = " ".join(text for _, text in section.chunks)
        for level in dict.fromkeys(lv for _, lv in result.missing):
            wanted = [p for p in result.missing if p[1] == level and keys[p] not in there]
            if not wanted:
                continue
            try:
                made = await draft.write_card(
                    self.llm,
                    self.cache,
                    source,
                    level,
                    section.focus,
                    self._checker(source),
                    0 if section.urgent else 2,
                )
            except LLMUnavailable as exc:
                log.warning("no draft", extra={"error": str(exc)[:300]})
                return
            rows = []
            for pair in wanted:
                laid = draft.lay_out(made.card, *pair)
                cfg = self.prompts.intelligences[pair[0]]
                fmt = _Format(
                    intelligence=pair[0], level=level, title=laid["title"], blocks=laid["blocks"]
                )
                if content := clean_format(fmt, cfg["blocks"], section.chunk_ords):
                    rows.append(
                        FormatRow(
                            cache_key=keys[pair],
                            text_hash=section.text_hash,
                            intelligence=pair[0],
                            dikw_level=level,
                            prompt_version=self.prompts.version,
                            content=content,
                            model=made.model[:64],
                            draft=hosted,  # with no hosted model it is the final version
                        )
                    )
            await self.cache.put_formats(rows)
            result.drafted += len(rows)
        if not hosted:
            result.missing = []

    async def _verify(
        self,
        section: SectionInput,
        system: str,
        rows: list[FormatRow],
        concepts: Sequence[str],
        keys: dict[Pair, str],
        result: SectionResult,
        source: str,
    ) -> list[FormatRow]:
        """Formats with too many unsupported sentences, or too thin to teach, get one more try.
        The better version is kept, and flagged if the section still does not support it. When the
        NLI service is away, only the length is judged."""

        async def score(batch: list[FormatRow]) -> tuple[list[FormatRow], list[str], bool]:
            if self.nli is None or language(source) != "en":  # the model knows English only
                return batch, [], False
            try:
                verdicts = await faithfulness.check(self.nli, [r.content for r in batch], source)
            except InferenceUnavailable:
                return batch, [], False
            pairs = list(zip(batch, verdicts, strict=True))
            scored = [replace(r, faithfulness=v.score, flagged=not v.ok) for r, v in pairs]
            return scored, [c for _, v in pairs if not v.ok for c in v.unsupported], True

        def rank(r: FormatRow) -> tuple[bool, bool, float]:
            # No score: nothing factual is in it, so nothing is unsupported either.
            score = 1.0 if r.faithfulness is None else r.faithfulness
            return not r.flagged, not is_thin(r.content, source), score

        scored, avoid, checked = await score(rows)
        best = {(r.intelligence, r.dikw_level): r for r in scored}
        result.checked += len(best) if checked else 0
        thin = [pair for pair, r in best.items() if is_thin(r.content, source)]
        failed = [pair for pair, r in best.items() if r.flagged or pair in thin]
        result.thin += len(thin)
        if failed:
            # What passed is readable now, not after the second try.
            await self.cache.put_formats([r for p, r in best.items() if p not in failed])
            try:
                again, call = await self._call(
                    section, system, failed, concepts, keys, avoid, longer=bool(thin)
                )
                result.calls.append(asdict(call))
                result.regenerated += len(again)
                for r in (await score(again))[0]:
                    pair = r.intelligence, r.dikw_level
                    best[pair] = max(best[pair], r, key=rank)
            except LLMUnavailable as exc:
                log.warning("no second try for weak formats", extra={"error": str(exc)[:200]})
        result.flagged += sum(r.flagged for r in best.values())
        return list(best.values())

    async def _call(
        self,
        section: SectionInput,
        system: str,
        batch: list[Pair],
        concepts: Sequence[str],
        keys: dict[Pair, str],
        avoid: Sequence[str] = (),
        longer: bool = False,
    ) -> tuple[list[FormatRow], LLMCall]:
        if self.llm is None:
            raise LLMUnavailable("no LLM configured")
        heading = (section.heading or "").replace('"', "'")
        text = "\n".join(f"[c{o}] {t}" for o, t in section.chunks)
        wanted = ", ".join(f"({i}, {lv})" for i, lv in batch)
        user = (
            f"COURSE KEY CONCEPTS: {', '.join(concepts[:20]) or 'none'}\n\n"
            f'<section_text heading="{heading}">\n{text}\n</section_text>\n\n'
            f"Produce exactly these formats (intelligence, level): {wanted}"
        ) + write_in(language(text))
        if section.focus:
            user += (
                f'\n\nThe learner answered questions about "{section.focus}" wrong after reading '
                "this section. Write only about that concept: what it is, how it works, and how it "
                "differs from what it is easily confused with, as far as the section says so."
            )
        if avoid:
            listed = "\n".join(f"- {c[:200]}" for c in avoid[:12])
            user += (
                "\n\nA previous draft stated these things, which the section does not say. Leave "
                f"them out and state only facts written in the section:\n{listed}"
            )
        if longer:
            user += (
                "\n\nA previous draft was too short to learn from. Write at least 3 blocks and 100 "
                "words per format, and cover all the main points of the section."
            )
        allowed = set(batch)

        def parse(raw: Any) -> list[FormatRow]:
            rows: dict[Pair, FormatRow] = {}
            for fmt in _Response.model_validate(raw).formats:
                pair = (fmt.intelligence, fmt.level)
                if pair not in allowed or pair in rows:
                    continue
                cfg = self.prompts.intelligences[fmt.intelligence]
                content = clean_format(fmt, cfg["blocks"], section.chunk_ords)
                if content is not None:
                    rows[pair] = FormatRow(
                        cache_key=keys[pair],
                        text_hash=section.text_hash,
                        intelligence=pair[0],
                        dikw_level=pair[1],
                        prompt_version=self.prompts.version,
                        content=content,
                        model="",
                    )
            if not rows:
                raise ValueError("no valid format in the response")
            return list(rows.values())

        rows, call = await self.llm.structured(
            system=system,
            user=user,
            schema_name="lesson_formats",
            schema=RESPONSE_SCHEMA,
            parse=parse,
            max_tokens=MAX_TOKENS_PER_FORMAT * len(batch) + 600,
            only=HOSTED,
            max_wait=self.max_wait,
        )
        rows = [FormatRow(**{**asdict(r), "model": call.model}) for r in rows]
        return rows, call


# --- graph: fan out over sections (LangGraph Send) ---------------------------------------------


class GenerationState(TypedDict, total=False):
    sections: list[SectionInput]
    intelligences: list[str]
    levels: list[str]
    concepts: list[str]
    results: Annotated[list[SectionResult], operator.add]


class SectionTask(TypedDict):
    section: SectionInput
    intelligences: list[str]
    levels: list[str]
    concepts: list[str]


def build_generation_graph(generator: FormatGenerator):
    async def run_section(task: SectionTask) -> GenerationState:
        result = await generator.ensure_section(
            task["section"], task["intelligences"], task["levels"], task["concepts"]
        )
        return {"results": [result]}

    def fan_out(state: GenerationState) -> list[Send]:
        # Sections are dispatched in order; the generator's semaphore bounds concurrency, so
        # the first section is generated first and is readable while the rest continue.
        return [
            Send(
                "section",
                {
                    "section": s,
                    "intelligences": state["intelligences"],
                    "levels": state["levels"],
                    "concepts": state["concepts"],
                },
            )
            for s in state["sections"]
        ]

    graph = StateGraph(GenerationState)
    graph.add_node("section", run_section)
    graph.add_conditional_edges(START, fan_out, ["section"])
    graph.add_edge("section", END)
    return graph.compile()


Level = Literal["data", "information", "knowledge", "wisdom"]


def summarize(results: Sequence[SectionResult]) -> dict[str, Any]:
    calls = [c for r in results for c in r.calls]
    scores = [g for r in results for g in r.grounding]
    first = min(results, key=lambda r: r.section_ord, default=None)
    return {
        "sections": len(results),
        "generated": sum(r.generated for r in results),
        "cached": sum(r.cached for r in results),
        "missing": sum(len(r.missing) for r in results),
        "drafted": sum(r.drafted for r in results),
        "calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "cached_tokens": sum(c["cached_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "models": sorted({c["model"] for c in calls}),
        "grounding_mean": round(sum(scores) / len(scores), 3) if scores else None,
        "checked": sum(r.checked for r in results),
        "regenerated": sum(r.regenerated for r in results),
        "thin": sum(r.thin for r in results),
        "flagged": sum(r.flagged for r in results),
        "first_section_seconds": first.seconds if first else None,
    }
