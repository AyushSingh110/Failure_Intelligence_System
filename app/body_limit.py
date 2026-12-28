"""
Request body size cap (WP-023).

A pure ASGI middleware, so it sees the body as it streams in and never buffers
more than the cap:

- a declared Content-Length above the cap is refused with 413 before any of the
  body is read;
- a body without Content-Length (chunked) is counted as it arrives, and reading
  stops with 413 as soon as the count passes the cap;
- a malformed Content-Length is refused with 400.

The limit is MAX_REQUEST_BODY_BYTES (default 1 MiB). It applies to HTTP
requests only; WebSocket traffic passes through.
"""
from __future__ import annotations

import json
import logging
import os

from starlette.exceptions import HTTPException

logger = logging.getLogger(__name__)

MAX_BODY_ENV = "MAX_REQUEST_BODY_BYTES"
DEFAULT_MAX_BODY_BYTES = 1024 * 1024


def max_body_bytes() -> int:
    raw = (os.getenv(MAX_BODY_ENV) or "").strip()
    if not raw:
        return DEFAULT_MAX_BODY_BYTES
    try:
        value = int(raw)
    except ValueError:
        logger.warning("invalid %s=%r; using the default %d", MAX_BODY_ENV, raw, DEFAULT_MAX_BODY_BYTES)
        return DEFAULT_MAX_BODY_BYTES
    return value if value > 0 else DEFAULT_MAX_BODY_BYTES


class _BodyTooLarge(HTTPException):
    """Raised from receive(). An HTTPException, so FastAPI's body parser re-raises
    it as 413 instead of turning it into a generic 400."""

    def __init__(self, limit: int):
        super().__init__(status_code=413, detail=f"Request body exceeds the {limit}-byte limit.")


class BodySizeLimitMiddleware:
    def __init__(self, app, max_bytes: int | None = None):
        self.app = app
        self._fixed = max_bytes

    def _limit(self) -> int:
        return self._fixed if self._fixed is not None else max_body_bytes()

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        limit = self._limit()

        declared = None
        for name, value in scope.get("headers") or []:
            if name.lower() == b"content-length":
                try:
                    declared = int(value.decode("latin-1").strip())
                    if declared < 0:
                        raise ValueError
                except ValueError:
                    await _reply(send, 400, "Malformed Content-Length header.")
                    return
                break
        if declared is not None and declared > limit:
            await _reply(send, 413, f"Request body exceeds the {limit}-byte limit.")
            return

        received = 0
        started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body") or b"")
                if received > limit:
                    raise _BodyTooLarge(limit)
            return message

        async def tracking_send(message):
            nonlocal started
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            # Raised outside a route's body parser (for example by another
            # middleware reading the body). Answer it here if nothing was sent.
            if started:
                raise
            await _reply(send, 413, f"Request body exceeds the {limit}-byte limit.")


async def _reply(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                            (b"connection", b"close")]})
    await send({"type": "http.response.body", "body": body})
