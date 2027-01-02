"""Quiz agent (F11): one call writes 3 questions for each of the course's main concepts.

The cheap hosted model goes first (spec section 9); the strong one takes over if it fails. The LLM
names the right answer and three distractors; positions are shuffled here, so the answer's place
carries no hint. At the factual levels, questions whose explanation the source does not support are
dropped.
"""

import importlib.resources
import json
import logging
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from content_service.cache import Cache, CachedResponse, sha256_hex
from content_service.inference import InferenceUnavailable
from content_service.pipeline import draft, faithfulness
from content_service.pipeline.generate import HOSTED
from content_service.pipeline.language import language, write_in
from content_service.pipeline.llm import LLMClient, LLMUnavailable

log = logging.getLogger(__name__)

CONCEPTS = 4
PER_CONCEPT = 3
MIN_PER_CONCEPT = 2  # one question is too little evidence for a mastery estimate
PASSAGE_CHARS = 1800
MAX_TOKENS = 4000
FACTUAL_LEVELS = {"data", "information"}
FORBIDDEN = ("all of the above", "none of the above", "both a and", "the passage", "the text above")

_root = importlib.resources.files("content_service.prompts")
SYSTEM = (_root / "quiz.md").read_text(encoding="utf-8")
LEVEL_RULES: dict[str, str] = json.loads((_root / "quiz_levels.json").read_text(encoding="utf-8"))
PROMPT_VERSION = sha256_hex(SYSTEM, json.dumps(LEVEL_RULES, sort_keys=True))[:12]

SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["concept", "stem", "answer", "distractors", "explanation"],
                "properties": {
                    "concept": {"type": "integer"},
                    "stem": {"type": "string"},
                    "answer": {"type": "string"},
                    "distractors": {"type": "array", "items": {"type": "string"}},
                    "explanation": {"type": "string"},
                },
            },
        }
    },
}


@dataclass(frozen=True, slots=True)
class QuizConcept:
    id: Any
    name: str
    definition: str | None
    passage: str
    page: int


@dataclass(frozen=True, slots=True)
class Question:
    concept: int  # position in the list of concepts
    stem: str
    options: tuple[str, ...]
    correct: int
    explanation: str


class _Raw(BaseModel):
    model_config = ConfigDict(extra="ignore")

    concept: int
    stem: str
    answer: str
    distractors: list[str]
    explanation: str


class _Response(BaseModel):
    questions: list[_Raw]


def _clean(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit]


def clean_question(raw: _Raw, concepts: int) -> Question | None:
    """A usable question, or None: four different short options and no give-away wording."""
    stem, explanation = _clean(raw.stem, 400), _clean(raw.explanation, 500)
    options = [_clean(o, 200) for o in (raw.answer, *raw.distractors[:3])]
    texts = " ".join([stem, *options]).lower()
    if (
        not 1 <= raw.concept <= concepts
        or len(stem) < 10
        or not explanation
        or len(options) != 4
        or not all(options)
        or len({o.casefold().rstrip(".") for o in options}) != 4
        or any(phrase in texts for phrase in FORBIDDEN)
    ):
        return None
    # Seeded by the question itself: a cached answer always gives the same quiz.
    order = list(range(4))
    random.Random(stem).shuffle(order)  # noqa: S311 (layout, not a secret)
    return Question(
        concept=raw.concept - 1,
        stem=stem,
        options=tuple(options[i] for i in order),
        correct=order.index(0),
        explanation=explanation,
    )


_WORD = re.compile(r"\w+")
SAME_QUESTION = 0.7  # share of words two stems have in common


def _repeats(stem: str, asked: Sequence[set[str]]) -> bool:
    words = set(_WORD.findall(stem.lower()))
    return any(len(words & a) >= SAME_QUESTION * len(words | a) for a in asked)


def validate(raw: Any, concepts: int, avoid: Sequence[str] = ()) -> list[Question]:
    """Keep well-formed questions, at most 3 per concept; raise if too little is left.
    ``avoid``: stems the learners have already seen."""
    asked = [set(_WORD.findall(stem.lower())) for stem in avoid]
    groups: dict[int, dict[str, Question]] = defaultdict(dict)
    for item in _Response.model_validate(raw).questions:
        question = clean_question(item, concepts)
        if question is not None and _repeats(question.stem, asked):
            continue
        if question is not None and len(groups[question.concept]) < PER_CONCEPT:
            groups[question.concept].setdefault(question.stem.casefold(), question)
    kept = [g for _, g in sorted(groups.items()) if len(g) >= MIN_PER_CONCEPT]
    if len(kept) < min(2, concepts):
        raise ValueError("too few valid questions")
    return [q for group in kept for q in group.values()]


async def _drop_unsupported(
    questions: list[Question], concepts: Sequence[QuizConcept], nli: faithfulness.Nli
) -> list[Question]:
    """Remove questions whose explanation the source contradicts or never states, as long as the
    concept keeps enough questions."""
    source = " ".join(c.passage for c in concepts)
    contents = [
        {"blocks": [{"kind": "paragraph", "text": q.explanation, "items": []}]} for q in questions
    ]
    verdicts = await faithfulness.check(nli, contents, source)
    left: dict[int, int] = defaultdict(int)
    for q in questions:
        left[q.concept] += 1
    kept = []
    for q, verdict in zip(questions, verdicts, strict=True):
        if verdict.score == 0 and left[q.concept] > MIN_PER_CONCEPT:
            left[q.concept] -= 1
        else:
            kept.append(q)
    return kept


@dataclass(frozen=True, slots=True)
class QuizResult:
    questions: list[Question]
    model: str
    call: dict[str, Any] | None  # None: served from the cache, 0 tokens
    dropped: int


_TAG = re.compile(r"</?\s*concept\b[^>]*>?", re.I)


def build_prompt(concepts: Sequence[QuizConcept], avoid: Sequence[str] = ()) -> str:
    parts = []
    for n, c in enumerate(concepts, 1):
        name = c.name.replace('"', "'")
        passage = _TAG.sub(" ", c.passage[:PASSAGE_CHARS])  # the PDF is data: no fake tags
        definition = f"Definition: {c.definition}\n" if c.definition else ""
        parts.append(f'<concept n="{n}" name="{name}">\n{definition}{passage}\n</concept>')
    prompt = "\n\n".join(parts) + f"\n\nWrite {PER_CONCEPT} questions for each concept."
    if avoid:
        listed = "\n".join(f"- {stem[:160]}" for stem in avoid)
        prompt += (
            "\n\nThe learners have already seen the questions below. Ask about other points, or "
            f"make them use the same point in a new way; never repeat or reword one:\n{listed}"
        )
    return prompt


async def generate_quiz(
    llm: LLMClient | None,
    cache: Cache,
    level: str,
    concepts: Sequence[QuizConcept],
    nli: faithfulness.Nli | None = None,
    max_wait: float = 65.0,
    avoid: Sequence[str] = (),
) -> QuizResult:
    system = SYSTEM.replace("{level}", LEVEL_RULES[level])
    code = language(" ".join(c.passage for c in concepts))
    user = build_prompt(concepts, avoid) + write_in(code)
    if code != "en":  # the fact check knows English only
        nli = None
    key = sha256_hex("quiz", PROMPT_VERSION, level, user)
    questions: list[Question] | None = None
    call = None
    hit = await cache.get_response(key)
    if hit is not None:
        try:
            questions, model = validate(hit.response, len(concepts), avoid), hit.model
        except ValueError:  # the rules got stricter since it was stored
            questions = None
    if questions is None:
        if llm is None:
            raise LLMUnavailable("no LLM configured")
        box: list[Any] = []

        def parse(raw: Any) -> list[Question]:
            found = validate(raw, len(concepts), avoid)
            box.append(raw)
            return found

        questions, made = await llm.structured(
            system=system,
            user=user,
            schema_name="quiz",
            schema=SCHEMA,
            parse=parse,
            max_tokens=MAX_TOKENS,
            only=HOSTED,
            max_wait=max_wait,
            prefer="secondary",
        )
        await cache.put_response(key, CachedResponse(made.endpoint, made.model, box[-1]))
        call, model = asdict(made), made.model
    kept = questions
    if nli is not None and level in FACTUAL_LEVELS:
        try:
            kept = await _drop_unsupported(questions, concepts, nli)
        except InferenceUnavailable:
            log.warning("quiz not checked against the source")
    return QuizResult(kept, model, call, len(questions) - len(kept))


async def simple_quiz(
    llm: LLMClient,
    concepts: Sequence[QuizConcept],
    others: Sequence[tuple[str, str | None]],
    nli: faithfulness.Nli | None = None,
) -> QuizResult:
    """Without the hosted models: each concept's name against its meaning, both ways round.

    The options are names and meanings of other concepts, so the answer key is always right. A
    small model that writes wrong options writes some that are right too. ``others``: names and
    definitions of more concepts of the course, for the options.
    """
    meanings, call = await draft.quiz_meanings(
        llm, [(c.name, c.definition, c.passage) for c in concepts], nli
    )
    known = {c.name: m for c, m in zip(concepts, meanings, strict=True) if m}
    pool = known | {n: m for n, d in others if (m := draft.meaning_of(n, d)) and n not in known}
    names = list(dict.fromkeys([c.name for c in concepts] + [n for n, _ in others]))
    questions = []
    for number, concept in enumerate(concepts, 1):
        name, meaning = concept.name, known.get(concept.name)
        if meaning is None:
            continue
        pairs = (
            (
                f"Which idea is described here? {meaning}",
                name,
                [n for n in names if n not in meaning and not _same_words(n, name)],
            ),
            (f"What is meant by “{name}”?", meaning, [m for m in pool.values() if m != meaning]),
        )
        for stem, answer, wrong in pairs:
            raw = _Raw(
                concept=number,
                stem=stem,
                answer=answer,
                distractors=random.Random(stem).sample(wrong, min(3, len(wrong))),  # noqa: S311
                explanation=f"{name}: {meaning}",
            )
            if question := clean_question(raw, len(concepts)):
                questions.append(question)
    asked = Counter(q.concept for q in questions)
    kept = [q for q in questions if asked[q.concept] >= MIN_PER_CONCEPT]
    if len({q.concept for q in kept}) < 2:
        raise LLMUnavailable("too few concepts with a meaning for a simple quiz")
    return QuizResult(
        kept, call.model if call else "definitions", asdict(call) if call else None, 0
    )


def _same_words(a: str, b: str) -> bool:
    """ "Water cycle" is no fair wrong answer to "Cycle": both could be right."""
    return bool(set(a.lower().split()) & set(b.lower().split()))
