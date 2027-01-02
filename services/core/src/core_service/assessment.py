"""The assessment graph (LangGraph): grade -> trace -> decide. It touches no database.

- grade: compare each answer with the key from content-service (F12).
- trace: replay the learner's history and ask inference-service for the mastery of every concept
  in the quiz (F13), and how long each will be remembered (F15). Without the models, a smoothed
  share correct and fixed intervals stand in, so learning never stops because of them.
- decide: remediate, review or advance, per concept and for the level (F14).
"""

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from core_service.clients import (
    MasteryEstimate,
    Quiz,
    QuizQuestion,
    ServiceClients,
    ServiceUnavailable,
)
from core_service.learning import NextStep, next_step
from prizma_common.kt import FEATURES, Learner

FALLBACK = "fallback"
SKILL_RATE = FEATURES.index("skill_rate")


@dataclass(frozen=True, slots=True)
class Graded:
    question: QuizQuestion
    choice: int
    correct: bool


@dataclass(frozen=True, slots=True)
class ConceptResult:
    concept_id: uuid.UUID
    concept: str
    estimate: MasteryEstimate
    first_answer_correct: bool  # the outcome of the previous prediction on this concept
    passed: bool  # every question on it was right
    half_life: float | None  # days; None: fixed review intervals
    next_step: NextStep


Skill = tuple[uuid.UUID, str]  # (concept, DIKW level)


class AssessmentState(TypedDict, total=False):
    quiz: Quiz
    answers: Mapping[uuid.UUID, int]
    history: Sequence[tuple[Skill, bool]]
    priors: Mapping[uuid.UUID, float]
    graded: list[Graded]
    estimates: dict[uuid.UUID, MasteryEstimate]
    half_lives: dict[uuid.UUID, float]
    concepts: list[ConceptResult]


def grade(state: AssessmentState) -> AssessmentState:
    answers = state["answers"]
    return {
        "graded": [
            Graded(q, answers[q.id], answers[q.id] == q.correct)
            for q in state["quiz"].questions
            if q.id in answers
        ]
    }


def make_trace(clients: ServiceClients):
    async def trace(state: AssessmentState) -> AssessmentState:
        level = state["quiz"].level
        learner = Learner()
        for skill, correct in state["history"]:
            learner.observe(skill, correct)
        for g in state["graded"]:
            learner.observe((g.question.concept_id, level), g.correct)
        concepts = list(dict.fromkeys(g.question.concept_id for g in state["graded"]))
        features = [learner.features((c, level), state["priors"][c]) for c in concepts]
        estimates, half_lives = await asyncio.gather(
            clients.mastery(features),
            clients.half_lives([learner.counts((c, level)) for c in concepts]),
            return_exceptions=True,
        )
        for failure in (estimates, half_lives):
            if isinstance(failure, BaseException) and not isinstance(failure, ServiceUnavailable):
                raise failure
        if isinstance(estimates, BaseException):
            estimates = [MasteryEstimate(f[SKILL_RATE], None, FALLBACK) for f in features]
        known = {} if isinstance(half_lives, BaseException) else half_lives
        return {
            "estimates": dict(zip(concepts, estimates, strict=True)),
            "half_lives": dict(zip(concepts, known, strict=True)) if known else {},
        }

    return trace


def decide(state: AssessmentState) -> AssessmentState:
    results = []
    for concept_id, estimate in state["estimates"].items():
        answers = [g for g in state["graded"] if g.question.concept_id == concept_id]
        results.append(
            ConceptResult(
                concept_id=concept_id,
                concept=answers[0].question.concept,
                estimate=estimate,
                first_answer_correct=answers[0].correct,
                passed=all(g.correct for g in answers),
                half_life=state["half_lives"].get(concept_id),
                next_step=next_step(estimate.p),
            )
        )
    return {"concepts": results}


def build_assessment_graph(clients: ServiceClients) -> Any:
    graph = StateGraph(AssessmentState)
    graph.add_node("grade", grade)
    graph.add_node("trace", make_trace(clients))
    graph.add_node("decide", decide)
    graph.add_edge(START, "grade")
    graph.add_edge("grade", "trace")
    graph.add_edge("trace", "decide")
    graph.add_edge("decide", END)
    return graph.compile()
