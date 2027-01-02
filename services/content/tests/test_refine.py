from content_service.pipeline.analysis import extract_candidates
from content_service.pipeline.chunking import build_chunks, to_blocks
from content_service.pipeline.pdf import extract_pages
from content_service.pipeline.refine import (
    LLMConcepts,
    build_digest,
    degraded_concepts,
    is_grounded,
    validate_refinement,
)


def _cands(sample_pdf):
    return extract_candidates(build_chunks(to_blocks(extract_pages(sample_pdf, 80))), 60)


def _ids(cands):
    return {c.key: f"c{i}" for i, c in enumerate(cands, start=1)}


def _concept(cid, name="", definition="", prerequisites=(), merge=()):
    return {
        "id": cid,
        "name": name,
        "definition": definition,
        "prerequisites": list(prerequisites),
        "merge": list(merge),
    }


def test_digest_is_compact_and_delimited(sample_pdf):
    cands = _cands(sample_pdf)
    digest = build_digest(["1 Photosynthesis"], cands)
    assert digest.startswith("<document_digest>") and digest.endswith("</document_digest>")
    assert "c1 | " in digest
    assert len(digest.split()) < 2000


def test_unknown_and_duplicate_ids_dropped(sample_pdf):
    cands = _cands(sample_pdf)
    ids = _ids(cands)
    result = LLMConcepts.model_validate(
        {
            "concepts": [
                _concept(ids["photosynthesis"], "Photosynthesis"),
                _concept("c999", "Quantum gravity", "Invented."),
                _concept(ids["photosynthesis"], "Photosynthesis again"),
            ]
        }
    )
    finals = validate_refinement(result, cands)
    assert [f.key for f in finals] == ["photosynthesis"]


def test_ungrounded_definition_and_invented_name_replaced(sample_pdf):
    cands = _cands(sample_pdf)
    ids = _ids(cands)
    result = LLMConcepts.model_validate(
        {
            "concepts": [
                _concept(
                    ids["atp"],
                    name="Adenosine triphosphate powerhouse",
                    definition="ATP was discovered by Karl Lohmann in 1929 in Berlin laboratories.",
                )
            ]
        }
    )
    (atp,) = validate_refinement(result, cands)
    assert atp.name == "ATP"  # invented wording rejected
    assert atp.definition.startswith("ATP is a molecule")  # falls back to the PDF's sentence


def test_grounded_definition_kept(sample_pdf):
    cands = _cands(sample_pdf)
    ids = _ids(cands)
    text = (
        "Chlorophyll is a green pigment that absorbs blue and red light and reflects green light."
    )
    result = LLMConcepts.model_validate(
        {"concepts": [_concept(ids["chlorophyll"], "Chlorophyll", text)]}
    )
    (chl,) = validate_refinement(result, cands)
    assert chl.definition == text


def test_bogus_merge_rejected_definition_not_borrowed(sample_pdf):
    cands = _cands(sample_pdf)
    ids = _ids(cands)
    result = LLMConcepts.model_validate(
        {"concepts": [_concept(ids["glucose"], "Glucose", merge=[ids["rubisco"]])]}
    )
    finals = validate_refinement(result, cands)
    assert [f.key for f in finals] == ["glucose"]
    assert finals[0].definition is None  # never rubisco's definition


def test_prerequisites_only_between_selected_and_acyclic(sample_pdf):
    cands = _cands(sample_pdf)
    ids = _ids(cands)
    p, c, r = ids["photosynthesis"], ids["calvin cycle"], ids["cellular respiration"]
    result = LLMConcepts.model_validate(
        {
            "concepts": [
                _concept(p, "Photosynthesis", prerequisites=[r]),  # cycle with the next line
                _concept(r, "Cellular respiration", prerequisites=[p, ids["glucose"]]),
                _concept(c, "Calvin cycle", prerequisites=[c, "c999"]),  # self + unknown
            ]
        }
    )
    finals = {f.key: f for f in validate_refinement(result, cands)}
    assert finals["cellular respiration"].prerequisites == ["photosynthesis"]
    assert finals["photosynthesis"].prerequisites == []  # the later-introduced edge is dropped
    assert finals["calvin cycle"].prerequisites == []


def test_degraded_mode_without_llm(sample_pdf):
    finals = degraded_concepts(_cands(sample_pdf))
    keys = {f.key for f in finals}
    assert {"photosynthesis", "calvin cycle", "cellular respiration"} <= keys
    assert len(finals) <= 25


def test_grounding_score():
    sources = ["Photosynthesis is the process by which green plants convert light energy."]
    assert is_grounded("Green plants convert light energy by photosynthesis.", sources)
    assert not is_grounded(
        "Photosynthesis evolved in cyanobacteria three billion years ago.", sources
    )
    assert not is_grounded("", sources)
