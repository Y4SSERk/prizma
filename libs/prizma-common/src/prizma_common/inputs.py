"""What every service does with input it cannot use: refuse it, and never with a 500."""

import json
from typing import Annotated, Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import AfterValidator


def _storable(value: str) -> str:
    """JSON can carry characters that neither Postgres nor UTF-8 can."""
    if "\x00" in value or any("\ud800" <= c <= "\udfff" for c in value):
        raise ValueError("contains a character that cannot be stored")
    return value


Storable = AfterValidator(_storable)
PlainStr = Annotated[str, Storable]


async def _invalid(_: Request, exc: Exception) -> Response:
    """422 without echoing the input: it can be a password, course text, or NaN (not JSON)."""
    errors: list[dict[str, Any]] = exc.errors() if isinstance(exc, RequestValidationError) else []
    detail = [{k: e[k] for k in ("type", "loc", "msg")} for e in errors]
    # Escaped to ASCII: a field name may hold a character that UTF-8 refuses.
    return Response(json.dumps({"detail": detail}), 422, media_type="application/json")


def refuse_cleanly(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, _invalid)
