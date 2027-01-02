"""Faithfulness of a generated format to its section (spec section 9), with the NLI model.

Only factual sentences are checked: questions, activities, dialogues, analogies, advice to the
reader and remarks about the layout state nothing about the source. A claim is supported when a
short passage of the section entails it, or already contains most of its words. Long premises made
the model reject correct claims (31% accepted instead of 62% on the golden formats), and its
"contradiction" label was often wrong, so it is not used.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from content_service.pipeline.refine import content_words

FACTUAL_KINDS = {"paragraph", "bullets", "table"}
CLAIM_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
SOURCE_SPLIT = re.compile(r"[•●▪]|(?<=[.!?:;])(?<!e\.g\.)(?<!i\.e\.)\s+|\s[\u2013-]\s")
NOT_A_CLAIM = re.compile(
    r"\?\s*$|\b(you|your|we|our|us|let's|imagine|picture|think of)\b"
    r"|\b(arrows?|nodes?|flowchart|diagram|mind ?map)\b"
    r"|^(the|this|each|every) (map|table|chart|list|timeline|row|column)\b",
    re.IGNORECASE,
)
MIN_CLAIM_WORDS = 5
MAX_CLAIMS = 8  # per format: bounds the NLI time of a section
FRAGMENT_WORDS = 45
CANDIDATES = 3
ENTAILED = 0.5
COVERED = 0.6
MIN_CLAIMS = 2  # one sentence is too little evidence to reject a whole format
MIN_SUPPORTED = 0.5  # share of supported claims under which a format is regenerated


class Nli(Protocol):
    async def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


class WordsOnly:
    """For a course that is not in English, the language of the model: a claim is supported when
    the section contains most of its words."""

    async def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [0.0] * len(pairs)


@dataclass(slots=True)
class Verdict:
    score: float | None = None  # share of supported claims; None when nothing is factual
    unsupported: list[str] = field(default_factory=list)
    claims: int = 0

    @property
    def ok(self) -> bool:
        return self.score is None or self.claims < MIN_CLAIMS or self.score >= MIN_SUPPORTED


def claims(content: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for block in content.get("blocks", []):
        if block["kind"] not in FACTUAL_KINDS:
            continue
        found += CLAIM_SPLIT.split(" ".join(block["text"].split()))
        if block["kind"] == "table":  # the first row is the header
            rows = block["items"][1:]
            found += [": ".join(c.strip() for c in r.split("|") if c.strip()) for r in rows]
        else:
            found += [s for item in block["items"] for s in CLAIM_SPLIT.split(item)]
    kept = [c for c in found if len(c.split()) >= MIN_CLAIM_WORDS and not NOT_A_CLAIM.search(c)]
    return list(dict.fromkeys(kept))[:MAX_CLAIMS]


def fragments(text: str) -> list[str]:
    out = []
    for part in SOURCE_SPLIT.split(" ".join(text.split())):
        words = part.split()
        out += [
            " ".join(words[i : i + FRAGMENT_WORDS]) for i in range(0, len(words), FRAGMENT_WORDS)
        ]
    return [f for f in out if len(f.split()) >= 3]


def evidence(claim: str, source: Sequence[tuple[str, set[str]]]) -> tuple[list[str], float]:
    """Passages most likely to support the claim, and the share of its words they contain."""
    words = content_words(claim)

    def rank(i: int) -> tuple[float, int]:
        return -len(words & source[i][1]) / (len(words) + 0.15 * len(source[i][1]) + 1), i

    best = sorted(range(len(source)), key=rank)[:CANDIDATES]
    passages = [source[i][0] for i in best]
    if len(best) > 1:
        passages.append(" ".join(source[i][0] for i in sorted(best)))
    known = set().union(*(source[i][1] for i in best))
    return passages, len(words & known) / max(len(words), 1)


async def check(nli: Nli, contents: Sequence[dict[str, Any]], text: str) -> list[Verdict]:
    """One verdict per format; all of a section's claims go to the model in shared batches."""
    source = [(f, content_words(f)) for f in fragments(text)]
    per_format = [claims(c) for c in contents]
    if not source:
        return [Verdict() for _ in contents]
    unique = list(dict.fromkeys(c for group in per_format for c in group))
    supported: dict[str, bool] = {}
    pairs: list[tuple[str, str]] = []
    for claim in unique:
        passages, covered = evidence(claim, source)
        supported[claim] = covered >= COVERED
        if not supported[claim]:
            pairs += [(p, claim) for p in passages]
    if pairs:
        for (_, claim), p in zip(pairs, await nli.entailment(pairs), strict=True):
            supported[claim] = supported[claim] or p >= ENTAILED
    verdicts = []
    for group in per_format:
        bad = [c for c in group if not supported[c]]
        score = round(1 - len(bad) / len(group), 3) if group else None
        verdicts.append(Verdict(score, bad, len(group)))
    return verdicts
