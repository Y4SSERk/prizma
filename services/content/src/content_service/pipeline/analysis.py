"""Concept candidates without an LLM: key phrases, definitions and first mentions (English).

Fast (about 1 s for 30 pages), deterministic and free. Its output is either the final result
(degraded mode) or a compact digest the LLM refines, which keeps each PDF to one small LLM call.
"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from content_service.pipeline.chunking import ChunkData, split_sentences


def _words(text: str) -> list[str]:
    return text.split()


STOPWORDS = frozenset(
    _words(
        """
        a about above after again against all almost along also although always am among an and
        another any are around as at be because been before being below between both but by can
        cannot could did do does doing done down during each either else enough etc even ever
        every few for from further get gets given had has have having he her here hers him his
        how however i if in into is it its itself just least less let like made make makes many
        may me might more most much must my near nearly neither no nor not now of off often on
        once one only onto or other others otherwise our ours out over own per perhaps rather
        same see seen several shall she should since so some such than that the their theirs
        them then there therefore these they this those though through thus to too toward
        towards under until up upon us usually very via was we well were what whatever when
        where whereas whether which while who whom whose why will with within without would yet
        you your yours first second third new different various important main certain specific
        particular general common simple usual similar called known termed refers defined means
        describes describe describes using used use uses including include includes based each
        every both however example examples e.g i.e take takes took taken taking place places
        occur occurs occurred produce produces produced release releases released convert
        converts converted contain contains contained split splits supply supplies supplied
        store stores stored transfer transfers build builds built repeat repeats perform
        performs performed attach attaches attaching depend depends look looks capture captures
        absorb absorbs absorbed reflect reflects reflected break breaks broken found find finds
        show shows shown give gives given provide provides provided allow allows allowed require
        requires required become becomes became lead leads led help helps helped need needs
        needed create creates created form formed forms cause causes caused remain remains
        increase increases decrease decreases change changes changed move moves moved keep keeps
        happen happens explain explains explained consider considers considered
        """
    )
)

GENERIC = frozenset(
    _words(
        """
        chapter section figure fig table page pages example exercise exercises question
        questions answer answers summary introduction conclusion review key term terms way ways
        thing things part parts type types number numbers case cases result results following
        student students learn learning objective objectives lesson lessons unit units overview
        content contents reference references note notes problem problems step steps time times
        lot kind kinds form forms amount amounts end order fact facts point points idea ideas
        level levels area areas group groups value values set sets list lists side sides work
        works study studies text book course process processes stage stages series role roles
        factor factors effect effects method methods approach approaches aspect aspects feature
        features property properties
        """
    )
)

_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]|[A-Za-z]|\d+(?:\.\d+)?|[^\sA-Za-z\d]")
_HEADING_NUMBER = re.compile(r"^(chapter\s+\d+[:.]?|\d+(\.\d+){0,3}\.?)\s*", re.IGNORECASE)
_DEFINITION = re.compile(
    r"^(?:(?:an?|the)\s+)?(?P<term>[A-Za-z][A-Za-z\s'\-]{1,60}?)\s*(?:\([^)]*\)\s*)?,?\s+"
    r"(?:(?:is|are)\s+(?:an?|the|one\s+of\s+the|defined\s+as)\s+"
    r"|refers?\s+to\s+|means\s+)",
    re.IGNORECASE,
)
_CALLED = re.compile(
    r"\b(?:called|known\s+as|termed)\s+(?:(?:an?|the)\s+)?(?P<term>[A-Za-z][A-Za-z\s'\-]{1,40})"
)

MAX_WORDS = 4


def singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "sis")):
        return word[:-1]
    return word


def normalize(phrase: str) -> str:
    return " ".join(singular(w) for w in phrase.lower().replace("-", " ").split())


@dataclass(slots=True)
class Candidate:
    key: str
    surfaces: Counter[str] = field(default_factory=Counter)
    count: int = 0
    chunk_ords: set[int] = field(default_factory=set)
    first_ord: int = 1 << 30
    first_page: int = 0
    in_heading: bool = False
    definition: str | None = None
    context: str | None = None
    score: float = 0.0

    @property
    def name(self) -> str:
        # Most frequent surface form, preferring a capitalised variant on ties.
        best = max(self.surfaces.items(), key=lambda kv: (kv[1], kv[0][:1].isupper()))[0]
        return best[0].upper() + best[1:] if best[:1].islower() and " " not in best else best


def _phrases(text: str, suffixes: bool = True) -> list[str]:
    """RAKE-style runs of content words, cut at stopwords, punctuation and numbers."""
    runs: list[list[str]] = []
    run: list[str] = []
    for token in _TOKEN.findall(text):
        low = token.lower()
        if not token[0].isalpha() or low in STOPWORDS or len(token) == 1:
            if run:
                runs.append(run)
            run = []
        else:
            run.append(token)
    if run:
        runs.append(run)
    out: list[str] = []
    for words in runs:
        if len(words) > MAX_WORDS:  # long runs: keep the trailing four words
            words = words[-MAX_WORDS:]
        # English noun phrases end with their head noun, and runs often start with a verb
        # ("convert light energy"), so also count every suffix: "light energy", "energy".
        starts = range(len(words)) if suffixes else range(1)
        out.extend(" ".join(words[i:]) for i in starts)
    return [p for p in out if _acceptable(p)]


def _acceptable(phrase: str) -> bool:
    words = phrase.lower().split()
    if any(w in GENERIC for w in (words[0], words[-1])):
        return False
    if len(words) == 1 and phrase.isupper() and len(phrase) >= 2:
        return True  # acronyms: ATP, DNA, GDP
    return not (len(words) == 1 and (len(words[0]) < 4 or words[0] in GENERIC))


def _definition_term(sentence: str) -> str | None:
    match = _DEFINITION.match(sentence)
    if match:
        term = match.group("term")
        if term and len(term.split()) <= MAX_WORDS:
            return normalize(term.strip())
    called = _CALLED.search(sentence)
    if called:
        words = []
        for word in called.group("term").split():
            if word.lower() in STOPWORDS:
                break
            words.append(word)
        if 0 < len(words) <= MAX_WORDS:
            return normalize(" ".join(words))
    return None


def extract_candidates(chunks: list[ChunkData], limit: int = 60) -> list[Candidate]:
    cands: dict[str, Candidate] = {}

    def touch(phrase: str, chunk: ChunkData, sentence: str | None, heading: bool) -> None:
        key = normalize(phrase)
        cand = cands.get(key)
        if cand is None:
            cand = cands[key] = Candidate(key)
        cand.surfaces[phrase] += 1
        if heading:
            cand.in_heading = True
            return
        cand.count += 1
        cand.chunk_ords.add(chunk.ord)
        if chunk.ord < cand.first_ord:
            cand.first_ord, cand.first_page = chunk.ord, chunk.page_start
            cand.context = sentence

    seen_headings: set[str] = set()
    for chunk in chunks:
        if chunk.heading and chunk.heading not in seen_headings:
            seen_headings.add(chunk.heading)
            title = _HEADING_NUMBER.sub("", chunk.heading).strip()
            phrases = _phrases(title, suffixes=False)
            if title and len(title.split()) <= MAX_WORDS and _acceptable(title):
                phrases.append(title)
            for phrase in phrases:
                touch(phrase, chunk, None, heading=True)
        for sentence in split_sentences(chunk.text.replace("\n\n", " ")):
            for phrase in _phrases(sentence):
                touch(phrase, chunk, sentence, heading=False)
            term = _definition_term(sentence)
            if term and term in cands and cands[term].definition is None:
                cands[term].definition = sentence[:400]

    # Heading-only phrases never seen in body text are titles, not concepts.
    pool = [c for c in cands.values() if c.count > 0]
    for cand in pool:
        multiword = len(cand.key.split()) > 1
        if cand.count < 2 and not cand.in_heading and cand.definition is None:
            continue
        cand.score = (
            math.log1p(cand.count)
            * (1 + math.log1p(len(cand.chunk_ords)))
            * (1.8 if cand.in_heading else 1.0)
            * (1.6 if cand.definition else 1.0)
            * (1.25 if multiword else 1.0)
        )
    pool = [c for c in pool if c.score > 0]
    _drop_subsumed(pool)
    pool = [c for c in pool if c.score > 0]
    pool.sort(key=lambda c: (-c.score, c.first_ord, c.key))
    return pool[:limit]


def _drop_subsumed(pool: list[Candidate]) -> None:
    """Zero out a phrase that almost only occurs inside a longer candidate ("cycle" vs
    "calvin cycle"), or a long phrase that is just a rare variant of a shorter one."""
    by_key = {c.key: c for c in pool}
    contains: dict[str, list[Candidate]] = defaultdict(list)
    for cand in pool:
        words = cand.key.split()
        for n in range(1, len(words)):
            for i in range(len(words) - n + 1):
                sub = " ".join(words[i : i + n])
                if sub in by_key:
                    contains[sub].append(cand)
    for sub, supers in contains.items():
        inner = by_key[sub]
        covered = sum(s.count for s in supers)
        if inner.count <= covered * 1.2 and not inner.in_heading and inner.definition is None:
            inner.score = 0.0


def heuristic_prerequisites(selected: list[Candidate]) -> dict[str, list[str]]:
    """Without an LLM: A is a prerequisite of B when B's definition mentions A and A appears
    earlier in the course. At most 3 per concept."""
    prereqs: dict[str, list[str]] = {}
    for b in selected:
        if not b.definition:
            continue
        text = " " + normalize(b.definition) + " "
        found = [
            a.key
            for a in selected
            if a.key != b.key and a.first_ord <= b.first_ord and f" {a.key} " in text
        ]
        if found:
            prereqs[b.key] = found[:3]
    return prereqs
