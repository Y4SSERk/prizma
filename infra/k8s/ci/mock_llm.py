"""A stand-in for the LLM: valid answers built from the request, so the pipeline runs unchanged.

Right quiz answers start with "right ", which scripts/smoke.py looks for.
"""

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from content_service.pipeline.generate import PROMPTS


def concepts(user: str) -> dict[str, Any]:
    ids = re.findall(r"^(c\d+) \| ", user, re.MULTILINE)[:6]
    empty = {"name": "", "definition": "", "prerequisites": [], "merge": []}
    return {"concepts": [{"id": i, **empty} for i in ids]}


def quiz(user: str) -> dict[str, Any]:
    seen = user.count("\n- ")  # an exam lists the questions it must not repeat
    questions = [
        {
            "concept": int(number),
            "stem": f"New{seen} question{seen} {i} on{seen} {name}?"
            if seen
            else f"Question {i} about {name}: which one is right?",
            "answer": f"right {name}",
            "distractors": [f"wrong {name} {k}" for k in "abc"],
            "explanation": f"The course says so about {name}.",
        }
        for number, name in re.findall(r'<concept n="(\d+)" name="([^"]+)">', user)
        for i in range(3)
    ]
    return {"questions": questions}


def formats(user: str) -> dict[str, Any]:
    wanted = re.findall(r"\((\w+), (\w+)\)", user.split("(intelligence, level):")[1])
    chunks = [int(c) for c in re.findall(r"\[c(\d+)\]", user)]
    found = re.search(r"\[c\d+\] ([^\[]{0,120})", user)
    text = found.group(1).strip() if found else ""
    out = []
    for intelligence, level in wanted:
        kind = PROMPTS.intelligences[intelligence]["blocks"][0]
        block: dict[str, Any] = {"kind": kind, "heading": "", "text": "", "items": []}
        if kind in ("paragraph", "mnemonic", "analogy"):
            block["text"] = text
        elif kind == "diagram":
            block["text"] = 'flowchart TD\n  A["Sun"] --> B["Vapour"]'
        elif kind == "table":
            block["items"] = ["Term | Meaning", f"{intelligence} | {text[:40]}"]
        else:
            block["items"] = [text]
        out.append(
            {
                "intelligence": intelligence,
                "level": level,
                "title": f"{intelligence} {level}",
                "blocks": [block],
                "source_chunks": chunks[:1],
            }
        )
    return {"formats": out}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = body["response_format"]["json_schema"]["name"]
        user = body["messages"][1]["content"]
        make = (
            concepts if name.startswith("course_concepts") else quiz if name == "quiz" else formats
        )
        message = {"content": json.dumps(make(user))}
        answer = json.dumps(
            {
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(user) // 4, "completion_tokens": 100},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()  # noqa: S104
