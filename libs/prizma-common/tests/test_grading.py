import pytest

from prizma_common.grading import FEATURES, content_words, features, is_empty, missing_words

REFERENCE = "Water evaporates from the ocean because the sun heats the surface."


def named(answer: str, *references: str, closeness: float = 0.5) -> dict[str, float]:
    references = references or (REFERENCE,)
    row = features(answer, references, [closeness] * len(references))
    return dict(zip(FEATURES, row, strict=True))


def test_endings_do_not_matter():
    assert content_words("The heated oceans are heating") == ["heat", "ocean", "heat"]


def test_the_reference_itself_scores_full_marks():
    same = named(REFERENCE)
    assert all(same[f] == 1 for f in FEATURES if f.endswith(("covered", "shared")))


def test_padding_an_answer_never_helps():
    short, padded = named("the sun heats water"), named("the sun heats water " + "blah bleh " * 30)
    # A new 4-letter piece can appear where the padding starts, hence the margin.
    assert all(padded[f] <= short[f] + 0.03 for f in FEATURES if f != "closeness")


def test_an_answer_about_something_else_shares_nothing():
    other = named("My bicycle needs two new wheels")
    assert other["words_covered"] == other["words_shared"] == other["pairs_covered"] == 0


def test_one_good_reference_is_enough():
    alone = named("the sun heats the water")
    both = named("the sun heats the water", "Plants make sugar from light.", REFERENCE)
    assert both["words_covered"] == alone["words_covered"]


def test_spelling_mistakes_still_count_a_little():
    wrong = named("watter evaporattes from the oshean, sunn heets the surfase")
    assert wrong["letters_covered"] > 0.2


@pytest.mark.parametrize("text", ["", "?!", "the of and", "yes", "water water water"])
def test_no_answer(text):
    assert is_empty(text)
    assert len(named(text)) == len(FEATURES)  # and nothing divides by zero


def test_other_scripts_are_read():
    assert not is_empty("الماء يتبخر من البحر")
    assert named("الماء يتبخر", "الماء يتبخر من البحر")["words_covered"] > 0.4


def test_missing_words_say_the_most_first():
    assert missing_words("The sun heats it", REFERENCE) == [
        "evaporates",
        "surface",
        "ocean",
        "Water",
    ]
    assert missing_words(REFERENCE, REFERENCE) == []
    assert len(missing_words("", "alpha bravo charlie delta foxtrot golfers hotel indian")) == 5


@pytest.mark.parametrize("references", [[], ["a"] * 4])
def test_one_to_three_references(references):
    with pytest.raises(ValueError, match="references"):
        features("x", references, [0.0] * len(references))
