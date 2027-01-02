# ruff: noqa: RUF001 (letters of other alphabets are meant here)
"""The language of a course, from its most common words. English unless the text says otherwise.

Key phrases are cut at function words, so each language needs its own. The fact check (an English
model) and the wording of the prompts depend on it too.
"""

import re
from collections import Counter

NAMES = {
    "ar": "Arabic",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "zh": "Chinese",
}
FUNCTION_WORDS = {
    "en": "the of and to in is are that it for as with was on by be this from which or an at have "
    "not they their has can these its but also when more than between into such",
    "fr": "le la les un une des du de et est sont dans par pour que qui ce cette ces se sa son ses "
    "au aux en sur avec ne pas plus ou mais donc il elle ils elles on nous vous leur leurs comme "
    "être avoir a ont été fait peut peuvent entre sans sous tout tous toute toutes aussi très "
    "lequel laquelle lesquels dont où si selon lors ainsi même après avant chaque autre autres",
    "es": "el la los las un una unos unas de del y es son en por para que se su sus al con no más "
    "o pero como este esta estos estas esto lo le les ha han fue ser entre sin sobre todo todos "
    "también muy cuando donde si ya porque cada otro otra otros puede pueden desde hasta",
    "de": "der die das den dem des ein eine einer eines einem einen und ist sind in im von zu zum "
    "zur mit für auf als auch es sie er wir nicht sich bei aus nach an am werden wird wurde oder "
    "aber wie dass diese dieser dieses durch über unter zwischen kann können hat haben nur sehr "
    "man wenn so noch mehr jede jeder vor",
    "pt": "o a os as um uma uns umas de do da dos das e é são em no na nos nas por para que se seu "
    "sua seus suas com não mais ou mas como este esta isto ao aos à às ele ela foi ser entre sem "
    "sobre todo todos também muito quando onde já pode podem cada outro outra pelo pela",
    "it": "il lo la i gli le un uno una di del della dei delle degli e è sono in nel nella per che "
    "si suo sua con non più o ma come questo questa questi al alla ai da dal dalla ha hanno essere "
    "tra fra senza su sul sulla tutto tutti anche molto quando dove può possono ogni altro",
    "ru": "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только "
    "ее мне было вот от меня еще нет о из ему при это этот эта эти для или если их чем где "
    "который которая которые которых через между также может быть есть является",
    "ar": "في من على إلى عن أن إن هو هي هذا هذه ذلك تلك التي الذي الذين و أو ثم كما كان كانت لا "
    "ما لم لن قد كل بين عند مع بعد قبل حيث حتى إذا بها به لها له فيها فيه منها أي غير بعض",
}
STOPWORDS = {code: frozenset(words.split()) for code, words in FUNCTION_WORDS.items()}
HEAD_FIRST = {"fr", "es", "pt", "it", "ar"}  # "énergie lumineuse": the noun opens the phrase
SAMPLE = 30_000  # characters
MIN_SHARE = 0.08  # of the words: under this (tables, code) the text says nothing about it
MIN_DIFFERENT = 3  # function words: an "x" or a "y" in a formula is none

_SCRIPTS = (
    ("ja", re.compile(r"[\u3040-\u30ff]")),
    ("zh", re.compile(r"[\u3400-\u9fff]")),
    ("ko", re.compile(r"[\uac00-\ud7af]")),
    ("ar", re.compile(r"[\u0600-\u06ff]")),
    ("ru", re.compile(r"[\u0400-\u04ff]")),
)
_OTHER = re.compile(r"[\u0370-\u03ff\u0530-\u05ff\u0900-\u109f]")
_LETTER = re.compile(r"[^\W\d_]")
_WORD = re.compile(r"[^\W\d_]+")


def language(text: str) -> str:
    """A code of ``NAMES``, or "other" for a script none of them uses."""
    text = text[:SAMPLE]
    letters = len(_LETTER.findall(text)) or 1
    for code, script in _SCRIPTS:
        if len(script.findall(text)) > (0.1 if code == "ja" else 0.3) * letters:
            return code
    if len(_OTHER.findall(text)) > 0.3 * letters:
        return "other"
    words = Counter(_WORD.findall(text.lower()))
    total = words.total() or 1
    share = {
        code: sum(words[w] for w in stop) / total
        for code, stop in STOPWORDS.items()
        if code not in ("ru", "ar")
    }
    best = max(share, key=lambda code: share[code])
    if sum(w in words for w in STOPWORDS[best]) < MIN_DIFFERENT:
        return "en"
    return best if share[best] >= MIN_SHARE and share[best] > 1.3 * share["en"] else "en"


def write_in(code: str) -> str:
    """For a prompt, which is in English and would pull the answer towards English."""
    if code == "en":
        return ""
    name = NAMES.get(code, "the language of the text")
    return f"\n\nThe course is not in English. Write every title, heading and sentence in {name}."
