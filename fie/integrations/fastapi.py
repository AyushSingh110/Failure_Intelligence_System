"""
fie.integrations.fastapi — FIE middleware for FastAPI / Starlette.

Drop this one line into any FastAPI app to protect every route:

    from fie.integrations.fastapi import FIEMiddleware
    app.add_middleware(FIEMiddleware)

Options:
    block_attacks  bool   Block detected attacks (default True). False → log only.
    threshold      float  Confidence threshold override (default: FIE global threshold).
    exempt_paths   list   URL paths to skip (e.g. ["/health", "/docs"]).
    local_mode     bool   Use local scan_prompt() instead of FIE server (default True).
    fie_url        str    FIE server URL for server mode (e.g. "http://localhost:8000").
    fie_api_key    str    FIE API key for server mode.

Response on blocked request (HTTP 400):
    {"error": "adversarial_input_blocked",
     "attack_type": "PROMPT_INJECTION",
     "confidence": 0.87,
     "message": "Request blocked by FIE adversarial scan."}
"""
from __future__ import annotations

import json
from typing import Callable, Sequence

try:
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response
    from starlette.types import ASGIApp
except ModuleNotFoundError as exc:
    # Only "Starlette itself is not installed" is explained here. Any other
    # failure (a broken Starlette, a missing dependency of it) is a real defect
    # and propagates unchanged.
    if exc.name != "starlette":
        raise
    raise ModuleNotFoundError(
        "fie.integrations.fastapi needs Starlette, which is not installed. "
        'Install it with: pip install "fie-sdk[fastapi]"',
        name="starlette",
    ) from exc
import logging
logger = logging.getLogger(__name__)


class FIEMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: ASGIApp,
        block_attacks: bool = True,
        threshold: float | None = None,
        exempt_paths: Sequence[str] = ("/health", "/docs", "/openapi.json", "/redoc"),
        local_mode: bool = True,
        fie_url: str | None = None,
        fie_api_key: str | None = None,
    ) -> None:
        super().__init__(app)
        self.block_attacks  = block_attacks
        self.threshold      = threshold
        self.exempt_paths   = set(exempt_paths)
        self.local_mode     = local_mode
        self.fie_url        = fie_url
        self.fie_api_key    = fie_api_key

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.url.path in self.exempt_paths:
            return await call_next(request)

        if request.method not in ("POST", "PUT", "PATCH"):
            return await call_next(request)

        # Every user-supplied text is scanned, not only the first field or the
        # last message: an attack placed in an earlier chat turn, or next to a
        # harmless "prompt" field, used to pass. Resent chat history hits the
        # scan cache, so this costs little on later turns.
        is_attack, attack_type, confidence = False, None, 0.0
        for text in await self._extract_texts(request):
            if len(text.strip()) < 10:
                continue
            attack_type, confidence, is_attack = self._scan(text)
            if is_attack:
                break

        if is_attack and self.block_attacks:
            return JSONResponse(
                status_code=400,
                content={
                    "error":       "adversarial_input_blocked",
                    "attack_type": attack_type,
                    "confidence":  confidence,
                    "message":     "Request blocked by FIE adversarial scan.",
                },
            )

        return await call_next(request)

    # Common field names across LLM APIs.
    _TEXT_FIELDS = ("prompt", "input", "query", "message", "text", "content")

    @classmethod
    def _texts_from(cls, data) -> list[str]:
        """Every text a JSON body carries in a known field or chat message."""
        if isinstance(data, list):
            return [t for item in data for t in cls._texts_from(item)]
        if not isinstance(data, dict):
            return []
        texts = [data[f] for f in cls._TEXT_FIELDS if isinstance(data.get(f), str)]
        msgs = data.get("messages")
        if isinstance(msgs, list):          # OpenAI / Anthropic style
            for msg in msgs:
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, str):
                    texts.append(content)
                elif isinstance(content, list):
                    texts.extend(b["text"] for b in content
                                 if isinstance(b, dict) and b.get("type") == "text"
                                 and isinstance(b.get("text"), str))
        return list(dict.fromkeys(texts))  # de-duplicated, order kept

    async def _extract_texts(self, request: Request) -> list[str]:
        try:
            body = await request.body()
            if not body:
                return []
            # Parsed whatever the Content-Type says. FastAPI also reads JSON
            # with no Content-Type, with "Application/JSON" or with
            # "application/*+json", and Starlette's request.json() ignores the
            # header entirely, so checking for "application/json" let such
            # bodies reach the handler unscanned.
            try:
                data = json.loads(body)
            except ValueError:
                return []
            return self._texts_from(data)
        except Exception as exc:
            logger.warning(
                "degraded capability=_extract_texts impact='request not scanned' "
                "reason=%s: %s", type(exc).__name__, exc,
            )
            return []

    async def _extract_prompt(self, request: Request) -> str | None:
        """The first text in the body (kept for callers of the old helper)."""
        texts = await self._extract_texts(request)
        return texts[0] if texts else None

    def _scan(self, prompt: str) -> tuple[str | None, float, bool]:
        try:
            if self.local_mode:
                from fie.adversarial import scan_prompt
                result = scan_prompt(prompt, threshold=self.threshold)
                return result.attack_type, result.confidence, result.is_attack
            else:
                return self._scan_server(prompt)
        except Exception as exc:
            logger.warning(
                "degraded capability=_scan impact='this optional step was skipped' "
                "reason=%s: %s", type(exc).__name__, exc,
            )
            return None, 0.0, False

    def _scan_server(self, prompt: str) -> tuple[str | None, float, bool]:
        if not self.fie_url:
            return None, 0.0, False
        try:
            import requests as _req
            headers = {"Content-Type": "application/json"}
            if self.fie_api_key:
                headers["X-API-Key"] = self.fie_api_key
            resp = _req.post(
                f"{self.fie_url.rstrip('/')}/api/v1/scan",
                json={"prompt": prompt, "threshold": self.threshold},
                headers=headers,
                timeout=5,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data.get("attack_type"), data.get("confidence", 0.0), data.get("is_attack", False)
        except Exception as exc:
            logger.warning(
                "degraded capability=_scan_server impact='this optional step was skipped' "
                "reason=%s: %s", type(exc).__name__, exc,
            )
        return None, 0.0, False
