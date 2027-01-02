"""Open-answer features, shared by training (ml) and serving (inference-service).

They compare an answer with one to three reference answers and never say which question it is, so
a model trained on ten school questions works on any other. Length is left out on purpose: people
reward it, so a model that sees it marks long nonsense up and short right answers down. Word lists
and endings are English; in other languages the words are compared as they are.
"""

import re
from collections.abc import Sequence
from itertools import pairwise

MAX_REFERENCES = 3
GRADES: tuple[str, ...] = ("wrong", "partial", "right")
FEATURES: tuple[str, ...] = (
    "closeness",  # embedding cosine to the closest reference
    "words_covered",  # share of a reference's words found in the answer
    "words_shared",  # share of the answer's words found in any reference
    "letters_covered",  # the same two with 4-letter pieces: forgives spelling
    "letters_shared",
    "pairs_covered",  # share of a reference's word pairs found in the answer
)
MIN_WORDS = 2  # fewer words that carry meaning is no answer, whatever the model says

_STOP = frozenset(
    re.findall(
        r"\w+",
        "a an the of to in and or is are was were be been it its this that these those for on with"
        " as by at from they them their he she his her i you we our my would could should can will"
        " if so not no do does did have has had what which who how there than then also because"
        " into about more one",
    )
)
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_ENDING = re.compile(r"(?:ing|edly|ed|es|s|ly)$")


def content_words(text: str) -> list[str]:
    words = (w for w in _WORD.findall(text.lower()) if w not in _STOP)
    return [_ENDING.sub("", w) if len(w) > 4 else w for w in words]


def _letters(text: str) -> set[str]:
    flat = " ".join(text.lower().split())
    return {flat[i : i + 4] for i in range(len(flat) - 3)}


def _share(part: set, whole: set) -> float:
    return len(part & whole) / max(len(whole), 1)


def features(answer: str, references: Sequence[str], closeness: Sequence[float]) -> list[float]:
    """``closeness``: the cosine between the answer and each reference, in the same order.

    Each measure keeps its best value over the references: matching one of them is enough.
    """
    if not 1 <= len(references) <= MAX_REFERENCES or len(references) != len(closeness):
        raise ValueError(f"one to {MAX_REFERENCES} references, each with its closeness")
    words = content_words(answer)
    found, pairs, letters = set(words), set(pairwise(words)), _letters(answer)
    known: set[str] = set()
    rows = []
    for reference in references:
        expected = content_words(reference)
        known |= set(expected)
        pieces = _letters(reference)
        rows.append(
            (
                _share(found, set(expected)),
                _share(pieces & letters, pieces),
                _share(letters & pieces, letters),
                _share(pairs, set(pairwise(expected))),
            )
        )
    covered, letters_covered, letters_shared, pairs_covered = (
        max(column) for column in zip(*rows, strict=True)
    )
    return [
        float(max(closeness)),
        covered,
        _share(known, found),
        letters_covered,
        letters_shared,
        pairs_covered,
    ]


def is_empty(answer: str) -> bool:
    return len(set(content_words(answer))) < MIN_WORDS


def missing_words(answer: str, reference: str, limit: int = 5) -> list[str]:
    """Words of the reference the answer does without, the longest first: they say the most."""
    found = set(content_words(answer))
    left = {
        w: None
        for w in (m.group() for m in _WORD.finditer(reference))
        if len(w) > 4 and (stems := content_words(w)) and stems[0] not in found
    }
    unique = {w.lower(): w for w in reversed(left)}
    return sorted(unique.values(), key=lambda w: (-len(w), w.lower()))[:limit]
