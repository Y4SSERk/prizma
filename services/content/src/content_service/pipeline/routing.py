"""Top-3 intelligence routing (spec F08): generate formats for 3 intelligences, not 9."""

from collections.abc import Sequence

# Gardner's 9 intelligences, in a fixed order that also breaks ties deterministically.
INTELLIGENCES: tuple[str, ...] = (
    "linguistic",
    "logical_mathematical",
    "spatial",
    "bodily_kinesthetic",
    "musical",
    "interpersonal",
    "intrapersonal",
    "naturalistic",
    "existential",
)

# Used until the MI test exists (week 5): a flat profile, so ties resolve to the three
# intelligences that text-first course material serves best.
DEFAULT_PROFILE: tuple[float, ...] = (0.5,) * len(INTELLIGENCES)


class InvalidProfile(ValueError):
    pass


def validate_profile(scores: Sequence[float]) -> list[float]:
    if len(scores) != len(INTELLIGENCES):
        raise InvalidProfile(f"expected {len(INTELLIGENCES)} scores, got {len(scores)}")
    out = []
    for score in scores:
        value = float(score)
        if not 0.0 <= value <= 1.0:  # also rejects NaN
            raise InvalidProfile("each score must be between 0 and 1")
        out.append(value)
    return out


def top_intelligences(scores: Sequence[float], k: int = 3) -> list[str]:
    profile = validate_profile(scores)
    ranked = sorted(range(len(profile)), key=lambda i: (-profile[i], i))
    return [INTELLIGENCES[i] for i in ranked[:k]]
