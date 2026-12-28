"""
Limits for the public Gradio demo on the Hugging Face Space (WP-023, D-086).

The demo runs a full scan for anyone, with no account. Without limits one
client could keep the process busy (a scan holds CPU for tens of milliseconds,
and longer for long prompts) or flood the feedback store. Here:

- prompts longer than FIE_DEMO_MAX_CHARS (default 8000, the same cap as the
  Playground and community feedback) are refused before scanning;
- scans and corrections are rate limited: per client when the client can be
  identified (FIE_DEMO_SCANS_PER_MINUTE, default 20, and
  FIE_DEMO_FEEDBACK_PER_MINUTE, default 5), otherwise with one shared budget.

Per-client limits need to know who the client is. With FIE_TRUSTED_PROXY_HOPS
set, "client" is the address the outermost trusted proxy recorded
(app.limiter.client_address). Without it (the default) the demo cannot tell
visitors apart behind a proxy, such as the Hugging Face Space's, so instead of
one strict budget shared by everyone it applies a looser shared budget:
FIE_DEMO_SHARED_SCANS_PER_MINUTE (default 240) and
FIE_DEMO_SHARED_FEEDBACK_PER_MINUTE (default 30). Set the hop count only after
checking how many proxies append to X-Forwarded-For; a wrong value lets callers
choose their own key.

This module has no Gradio import, so it can be tested without Gradio.
"""
from __future__ import annotations

import os

from app.limiter import SlidingWindowLimiter, client_address, trusted_proxy_hops


def _int_env(name: str, default: int) -> int:
    try:
        value = int((os.getenv(name) or "").strip() or default)
    except ValueError:
        return default
    return value if value > 0 else default


MAX_PROMPT_CHARS = _int_env("FIE_DEMO_MAX_CHARS", 8000)
scan_limiter = SlidingWindowLimiter(_int_env("FIE_DEMO_SCANS_PER_MINUTE", 20), 60.0)
feedback_limiter = SlidingWindowLimiter(_int_env("FIE_DEMO_FEEDBACK_PER_MINUTE", 5), 60.0)
shared_scan_limiter = SlidingWindowLimiter(_int_env("FIE_DEMO_SHARED_SCANS_PER_MINUTE", 240), 60.0)
shared_feedback_limiter = SlidingWindowLimiter(_int_env("FIE_DEMO_SHARED_FEEDBACK_PER_MINUTE", 30), 60.0)
_SHARED = "shared"


def _allow(per_client: SlidingWindowLimiter, shared: SlidingWindowLimiter, request) -> bool:
    if trusted_proxy_hops() and request is not None:
        return per_client.allow(client_address(request))
    return shared.allow(_SHARED)


def refuse_scan(prompt: str, request) -> str | None:
    """None if the scan may run; otherwise the message to show instead of a verdict."""
    if len(prompt) > MAX_PROMPT_CHARS:
        return (f"### Prompt too long\n\nThe demo scans prompts of up to {MAX_PROMPT_CHARS:,} characters. "
                f"This one has {len(prompt):,}. Shorten it, or run FIE locally for longer inputs.")
    if not _allow(scan_limiter, shared_scan_limiter, request):
        return ("### Too many scans\n\nThe demo is limited to a number of scans per minute. "
                "Wait a minute and try again, or run FIE locally.")
    return None


def refuse_feedback(request) -> str | None:
    """None if a correction may be recorded; otherwise the message to show."""
    if not _allow(feedback_limiter, shared_feedback_limiter, request):
        return "⚠️ Too many reports in the last minute. Wait a minute and try again."
    return None


def reset() -> None:
    for limiter in (scan_limiter, feedback_limiter, shared_scan_limiter, shared_feedback_limiter):
        limiter.reset()
