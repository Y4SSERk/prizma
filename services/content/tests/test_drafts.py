"""Lessons and quizzes by the local model while the hosted ones have no quota (draft.py)."""

import json
import uuid
from collections import Counter

import httpx
import pytest

from content_service import golden
from content_service.cache import MemoryCache
from content_service.pipeline import draft
from content_service.pipeline.analysis import Candidate
from content_service.pipeline.generate import (
    PROMPTS,
    FormatGenerator,
    SectionInput,
    _Format,
    clean_format,
    valid_mermaid,
)
from content_service.pipeline.llm import LLMClient, LLMEndpoint, LLMUnavailable
from content_service.pipeline.quiz import QuizConcept, simple_quiz
from content_service.pipeline.routing import INTELLIGENCES

SOURCE = (
    "Evaporation turns liquid water into vapour when the Sun heats it. Condensation turns the "
    "vapour into droplets as it cools. Precipitation returns the water to the ground as rain."
)
CARD = {
    "title": 'The "water" cycle <b>',
    "points": [
        "Evaporation turns liquid water into vapour when the Sun heats it.",
        "Condensation turns the vapour into droplets as it cools.",
        "Precipitation returns the water to the ground as rain.",
        "Dragons drink most of the water on Earth every single night.",
    ],
    "terms": [
        {"term": "Evaporation", "meaning": "liquid water turns into vapour"},
        {"term": "Condensation", "meaning": "the vapour turns into droplets"},
        {"term": "Magic", "meaning": "dragons breathe out the clouds at night"},
    ],
    "questions": ["What happens when vapour cools?", "Not a question"],
}


class Nli:
    async def entailment(self, pairs):
        return [0.0 for _ in pairs]  # only what the section says word for word is supported


class Models:
    """Hosted models that can be out of quota, and a local one."""

    def __init__(self, retry_after: float | None = 600) -> None:
        self.retry_after, self.calls, self.hosted_up = retry_after, [], False
        self.local_up = True

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(request.url.host)
        if request.url.host == "groq.test":
            if not self.hosted_up:
                wait = {} if self.retry_after is None else {"retry-after": str(self.retry_after)}
                return httpx.Response(429, headers=wait, text="quota")
            data = {
                "formats": [
                    {
                        "intelligence": "linguistic",
                        "level": "data",
                        "title": "By the large model",
                        "blocks": [{"kind": "paragraph", "text": SOURCE}],
                        "source_chunks": [1],
                    }
                ]
            }
        elif not self.local_up:
            raise httpx.ConnectError("Ollama is not running")
        elif body["response_format"]["json_schema"]["name"] == "meanings":
            data = {"meanings": [{"n": 1, "meaning": "liquid water turns into vapour"}]}
        else:
            data = CARD
        message = {"choices": [{"message": {"content": json.dumps(data)}}]}
        return httpx.Response(200, json=message)

    def client(self, key: str = "key") -> LLMClient:
        async def no_sleep(_: float) -> None:
            return None

        return LLMClient(
            [
                LLMEndpoint("primary", "https://groq.test/v1", "big", 5, key, True),
                LLMEndpoint("fallback", "http://ollama.test/v1", "llama", 5),
            ],
            httpx.AsyncClient(transport=httpx.MockTransport(self.handler)),
            sleep=no_sleep,
        )


def section() -> SectionInput:
    return SectionInput(0, "Water", [(1, SOURCE)], 1, 1, 60, uuid.uuid4().hex, urgent=True)


async def write(models, cache, sec, intelligences=("linguistic",), **kw):
    client = kw.pop("client", None) or models.client()
    writer = FormatGenerator(client, cache, nli=Nli(), drafts=True, max_wait=1)
    return await writer.ensure_section(sec, intelligences, ["data"], ["Evaporation"])


async def test_a_draft_while_the_quota_is_used_up_then_the_real_thing():
    models, cache, sec = Models(), MemoryCache(), section()
    first = await write(models, cache, sec)
    assert (first.drafted, first.generated, first.retry_after) == (1, 0, 600)
    assert first.missing == [("linguistic", "data")]  # the job comes back for it
    page = json.dumps(next(iter(cache.drafts.values())))
    assert "Condensation" in page and "ragons" not in page  # what the section does not say is gone

    calls = len(models.calls)
    again = await write(models, cache, sec)  # still no quota: nothing is written twice
    assert again.drafted == 0 and models.calls[calls:].count("ollama.test") == 0

    models.hosted_up = True
    last = await write(models, cache, sec)
    assert (last.generated, last.missing) == (1, [])
    assert next(iter(cache.formats.values()))["title"] == "By the large model"


async def test_one_local_call_serves_every_format():
    models, cache = Models(), MemoryCache()
    out = await write(models, cache, section(), INTELLIGENCES)
    assert out.drafted == 9 and models.calls.count("ollama.test") == 1


@pytest.mark.parametrize(
    ("wait", "drafted"), [(30, 0), (600, 1), (None, 1)], ids=["short", "long", "unknown"]
)
async def test_a_short_wait_is_better_than_a_draft(wait, drafted):
    assert (await write(Models(wait), MemoryCache(), section())).drafted == drafted


async def test_without_a_hosted_model_the_draft_is_the_lesson():
    models = Models()
    out = await write(models, MemoryCache(), section(), client=models.client(key=""))
    assert out.drafted == 1 and out.missing == []


async def test_the_golden_runner_scores_the_local_model_alone(pdf_factory):
    lines = ["The water cycle", *SOURCE.replace(". ", ".|").split("|")]
    models = Models()
    got = await golden.score_pdf(pdf_factory([lines]), models.client(key=""), MemoryCache(), 1)
    assert got["valid_rate"] == 1.0 and got["score"] > 0
    assert set(models.calls) == {"ollama.test"}


async def test_no_local_model_changes_nothing():
    models = Models()
    models.local_up = False
    out = await write(models, MemoryCache(), section())
    assert (out.drafted, out.missing, out.retry_after) == (0, [("linguistic", "data")], 600)


@pytest.mark.parametrize("level", ["data", "information", "knowledge", "wisdom"])
@pytest.mark.parametrize("intelligence", INTELLIGENCES)
def test_every_layout_is_a_valid_format(intelligence, level):
    for card in (CARD, CARD | {"terms": [], "questions": []}):
        laid = draft.lay_out(draft.read_card(card), intelligence, level)
        allowed = PROMPTS.intelligences[intelligence]["blocks"]
        assert {b["kind"] for b in laid["blocks"]} <= set(allowed)
        fmt = _Format(intelligence=intelligence, level=level, **laid)
        content = clean_format(fmt, allowed, [1])
        assert content and len(content["blocks"]) == len(laid["blocks"])
        for block in content["blocks"]:
            if block["kind"] == "diagram":
                assert valid_mermaid(block["text"]) and "<" not in block["text"]


def concept(name: str, definition: str | None) -> QuizConcept:
    return QuizConcept(uuid.uuid4(), name, definition, SOURCE, 1)


@pytest.mark.parametrize(
    ("name", "sentence", "meaning"),
    [
        ("Water cycle", "The water cycle is the movement of water.", "The movement of water."),
        (
            "ATP",
            "ATP (adenosine triphosphate) is the energy of the cell",
            "The energy of the cell.",
        ),
        (
            "Cellule",
            "La cellule est la plus petite unité du vivant.",
            "La plus petite unité du vivant.",
        ),
        ("Water vapour", "Evaporation is the change of water into water vapour.", None),
        ("Cell", "A cell is a room where one cell lives.", None),  # it gives the answer away
        ("Sun", "The Sun is hot.", None),
        ("Osmosis", "The way water moves through a wall", "The way water moves through a wall."),
        ("Sun", None, None),
    ],
)
def test_meaning_of(name, sentence, meaning):
    assert draft.meaning_of(name, sentence) == meaning


async def test_a_simple_quiz_always_has_the_right_key():
    models = Models()
    concepts = [
        concept("Evaporation", "The Sun causes evaporation."),  # no meaning: the local model's
        concept("Condensation", "Condensation is vapour that turns into droplets."),
        concept("Precipitation", "Precipitation is water that returns to the ground as rain."),
        concept("Sun", "The Sun is the star that heats the water on Earth."),
    ]
    others = [("Ocean", "The ocean is a very large body of salt water."), ("River", None)]
    made = await simple_quiz(models.client(), concepts, others, Nli())
    assert len(made.questions) == 8 and models.calls == ["ollama.test"]
    for q in made.questions:
        name = concepts[q.concept].name
        right = q.options[q.correct]
        assert len(set(q.options)) == 4
        if right == name:
            assert name.lower() not in q.stem.lower()  # the question does not give it away
        else:
            assert name in q.stem and name not in right


async def test_the_local_model_only_chooses_key_ideas():
    names = ["Slide", "Water cycle", "Bottle", "Condensation", "Sheet", "Evaporation"]
    found = [Candidate(n.lower(), Counter([n]), count=3, score=9 - i) for i, n in enumerate(names)]
    answers = iter([[4, 2, 6, 99, 2], [99, 98, 97, 96]])

    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps({"ids": next(answers)})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    local = [LLMEndpoint("fallback", "http://ollama.test/v1", "llama", 5)]
    llm = LLMClient(local, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    picked = await draft.pick_concepts(llm, found, ["The water cycle"])
    assert [c.name for c in picked] == ["Condensation", "Water cycle", "Evaporation"]
    assert [c.score for c in picked] == sorted((c.score for c in picked), reverse=True)
    assert await draft.pick_concepts(llm, found, []) is None  # numbers that are not on the list
    assert await draft.pick_concepts(LLMClient([], None), found, []) is None


async def test_too_little_for_a_quiz_waits_for_the_hosted_model():
    alone = [concept("Sun", "The Sun is the star that heats the water on Earth.")]
    with pytest.raises(LLMUnavailable):
        await simple_quiz(Models().client(), alone, [("Ocean", None)], Nli())
