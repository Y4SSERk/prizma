from content_service.pipeline.analysis import (
    _definition_term,
    extract_candidates,
    heuristic_prerequisites,
    normalize,
)
from content_service.pipeline.chunking import build_chunks, to_blocks
from content_service.pipeline.pdf import extract_pages


def _candidates(sample_pdf, limit=60):
    return extract_candidates(build_chunks(to_blocks(extract_pages(sample_pdf, 80))), limit)


def test_normalize_singularizes_and_lowercases():
    assert normalize("Light-Dependent Reactions") == "light dependent reaction"
    assert normalize("Mitochondria Processes") == "mitochondria process"
    assert normalize("Studies") == "study"
    assert normalize("Glass") == "glass"


def test_key_concepts_found_and_ranked(sample_pdf):
    cands = _candidates(sample_pdf)
    keys = [c.key for c in cands]
    for expected in (
        "photosynthesis",
        "calvin cycle",
        "cellular respiration",
        "atp",
        "chlorophyll",
    ):
        assert expected in keys
    # Headings + definitions push the main topics to the top.
    assert set(keys[:4]) >= {"photosynthesis", "calvin cycle", "cellular respiration"}


def test_generic_words_and_verbs_excluded(sample_pdf):
    keys = {c.key for c in _candidates(sample_pdf)}
    assert not keys & {"process", "stage", "take place", "takes place", "break", "chapter", "cycle"}


def test_definitions_and_first_mentions(sample_pdf):
    by_key = {c.key: c for c in _candidates(sample_pdf)}
    assert by_key["photosynthesis"].definition.startswith("Photosynthesis is the process")
    assert by_key["atp"].definition.startswith("ATP is a molecule")
    assert by_key["rubisco"].definition.endswith("is called rubisco.")
    assert by_key["photosynthesis"].first_page == 1
    assert by_key["glycolysis"].first_page == 4
    assert by_key["atp"].name == "ATP"


def test_definition_patterns():
    assert _definition_term("Osmosis is the movement of water across a membrane.") == "osmosis"
    assert _definition_term("A catalyst is a substance that speeds up a reaction.") == "catalyst"
    assert _definition_term("Entropy refers to disorder.") == "entropy"
    assert _definition_term("The enzyme that does this is called rubisco.") == "rubisco"
    assert _definition_term("Oxygen is released as a by-product.") is None
    assert _definition_term("Cells are small.") is None


def test_heuristic_prerequisites_point_backwards(sample_pdf):
    cands = _candidates(sample_pdf, 25)
    first = {c.key: c.first_ord for c in cands}
    prereqs = heuristic_prerequisites(cands)
    assert "cellular respiration" in prereqs.get("glycolysis", [])
    for concept, needed in prereqs.items():
        assert all(first[p] <= first[concept] for p in needed)
        assert concept not in needed
