"""scripts/smoke.py must clean up after itself and always print its report."""

import importlib.util
import json
from pathlib import Path

import httpx
import pytest

PATH = Path(__file__).resolve().parents[3] / "scripts" / "smoke.py"
spec = importlib.util.spec_from_file_location("smoke", PATH)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class Server:
    def __init__(self, teacher_fails: bool = False, erasure_fails: bool = False) -> None:
        self.teacher_fails = teacher_fails
        self.erasure_fails = erasure_fails
        self.logins = 0
        self.erased: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/register"):
            teacher = json.loads(request.content)["role"] == "teacher"
            return httpx.Response(500 if teacher and self.teacher_fails else 201)
        if path.endswith("/login"):
            self.logins += 1
            return httpx.Response(200, json={"access_token": f"t{self.logins}"})
        if request.method == "DELETE":
            self.erased.append(request.headers["authorization"].removeprefix("Bearer "))
            if len(self.erased) == 1 and self.erasure_fails:
                raise httpx.ConnectError("gone")
            return httpx.Response(204)
        return httpx.Response(200, text="<html>not JSON</html>")


def _run(server: Server) -> "smoke.Smoke":
    client = httpx.Client(base_url="http://app.test", transport=httpx.MockTransport(server))
    return smoke.Smoke(client, 1)


def test_the_student_is_erased_when_the_teacher_cannot_be_made():
    server = Server(teacher_fails=True)
    with pytest.raises(httpx.HTTPStatusError):
        _run(server).run(b"", full=False)
    assert server.erased == ["t1"]


def test_a_failed_erasure_does_not_stop_the_next_one_and_stays_reported():
    server = Server(erasure_fails=True)
    run = _run(server)
    with pytest.raises(ValueError):
        run.run(b"", full=False)
    assert server.erased == ["t1", "t2"]
    assert str(run.report["checks"]["account erased"]).startswith("FAILED")


def test_an_answer_that_is_not_json_still_gives_a_report(monkeypatch, capsys):
    transport = httpx.MockTransport(Server())
    client = httpx.Client(base_url="http://app.test", transport=transport)
    monkeypatch.setattr(smoke.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr("sys.argv", ["smoke.py", "--url", "http://app.test"])
    assert smoke.main() == 1
    assert "run" in json.loads(capsys.readouterr().out)["checks"]
