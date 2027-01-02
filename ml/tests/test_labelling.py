import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pandas as pd
import pytest

from content_service.pipeline.llm import LLMUnavailable
from prizma_ml import label, suggest
from prizma_ml.schemas import LABELS_SCHEMA


def chunks(n: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"chunk_hash": f"{i:064x}", "pdf_id": "b", "heading": None, "text": f"text {i}"}
            for i in range(n)
        ]
    )


@pytest.fixture
def session(tmp_path):
    frame = chunks()
    return label.Session(
        frame, dict.fromkeys(frame["chunk_hash"], "data"), tmp_path / "dikw.csv", seed=1
    )


def test_blind_items_hide_the_suggestion(session):
    items = session.state()["items"]
    assert [i["blind"] for i in items] == [True] * 50 + [False] * 10
    assert all(i["suggested"] is None for i in items[:50])
    assert all(i["suggested"] == "data" for i in items[50:])


def test_answers_are_saved_changed_skipped_and_resumed(session):
    first, second = (i["id"] for i in session.state()["items"][:2])
    session.answer(first, "wisdom")
    session.answer(first, "knowledge")
    session.answer(second, "data")
    session.answer(second, "skip")
    saved = LABELS_SCHEMA.validate(pd.read_csv(session.path))
    assert saved[["chunk_hash", "label"]].values.tolist() == [[first, "knowledge"]]
    again = label.Session(chunks(), {}, session.path, seed=1).state()["items"]
    assert [i["label"] for i in again[:3]] == ["knowledge", "skip", None]
    with pytest.raises(ValueError):
        session.answer(first, "opinion")
    with pytest.raises(ValueError):
        session.answer("nope", "data")


def test_accepted_suggestions_stay_marked_until_a_person_answers(session):
    first, second = (i["id"] for i in session.state()["items"][:2])
    session.answer(first, "wisdom")
    assert session.accept_suggestions() == 59
    saved = LABELS_SCHEMA.validate(pd.read_csv(session.path)).set_index("chunk_hash")
    assert saved.loc[first, ["label", "source"]].tolist() == ["wisdom", "human"]
    assert saved.loc[second, ["label", "source"]].tolist() == ["data", "llm"]
    assert saved["blind"].sum() == 1  # an accepted suggestion is not a blind human label
    again = label.Session(chunks(), {}, session.path, seed=1)
    assert again.state()["items"][1]["label"] is None  # still to be confirmed on the page
    again.answer(second, "data")
    assert pd.read_csv(session.path).set_index("chunk_hash").loc[second, "source"] == "human"


def test_server_saves_and_refuses_other_sites(session):
    server = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = server.server_address[1]
    server.RequestHandlerClass = label.make_handler(session, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/"
    item = session.state()["items"][0]["id"]

    def post(body: dict, **headers) -> int:
        req = urllib.request.Request(url, json.dumps(body).encode(), headers)
        try:
            return urllib.request.urlopen(req, timeout=5).status  # noqa: S310
        except urllib.error.HTTPError as exc:
            return exc.code

    try:
        assert b"label chunks" in urllib.request.urlopen(url, timeout=5).read()
        assert post({"id": item, "label": "data"}, Origin="https://evil.example") == 403
        assert post({"id": item, "label": "data"}, Host="evil.example") == 403
        assert session.labels == {}
        assert post({"id": item, "label": "bad"}) == 400
        assert post({"id": item, "label": "data"}) == 200
        assert session.labels == {item: "data"}
    finally:
        server.shutdown()
        server.server_close()


def test_kappa_uses_only_blind_labels():
    frame = pd.DataFrame(
        {
            "label": ["data", "wisdom", "data", "wisdom", "data"],
            "suggested": ["data", "wisdom", "data", "wisdom", "wisdom"],
            "blind": [True, True, True, True, False],
        }
    )
    assert label.kappa(frame) == {"blind_labels": 4, "agreement": 1.0, "cohen_kappa": 1.0}


async def test_suggestions_resume_after_quota():
    class Llm:
        calls = 0

        async def structured(self, *, user, parse, **_):
            self.calls += 1
            if self.calls == 3:
                raise LLMUnavailable("quota")
            n = user.count("<passage n=")
            raw = {"labels": [{"n": i, "level": "data"} for i in range(1, n + 1)]}
            return parse(raw), type("Call", (), {"endpoint": "fake"})

    done, saves, llm = {}, [], Llm()
    assert not await suggest.suggest(chunks(25), done, llm, lambda d: saves.append(len(d)))
    assert saves == [10, 20]
    assert await suggest.suggest(chunks(25), done, llm, lambda d: saves.append(len(d)))
    assert len(done) == 25 and llm.calls == 4


def test_incomplete_llm_answer_is_rejected():
    with pytest.raises(ValueError):
        suggest.parse(2)({"labels": [{"n": 1, "level": "data"}]})
