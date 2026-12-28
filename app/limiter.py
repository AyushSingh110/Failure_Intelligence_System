from __future__ import annotations
import inspect
import ipaddress
import logging
import os
import threading
import time
from collections import deque
logger = logging.getLogger(__name__)

# How many reverse proxies in front of the server append to X-Forwarded-For
# (WP-023). 0, the default, ignores the header entirely: the socket address is
# the client. Set it only to the number of proxies you run and trust.
TRUSTED_PROXY_HOPS_ENV = "FIE_TRUSTED_PROXY_HOPS"


def _socket_address(request) -> str:
    client = getattr(request, "client", None)
    return getattr(client, "host", None) or "127.0.0.1"


def trusted_proxy_hops() -> int:
    raw = (os.getenv(TRUSTED_PROXY_HOPS_ENV) or "0").strip()
    try:
        hops = int(raw)
    except ValueError:
        logger.warning("invalid %s=%r; forwarded headers are ignored", TRUSTED_PROXY_HOPS_ENV, raw)
        return 0
    return hops if 0 <= hops <= 10 else 0


def client_address(request) -> str:
    """
    The address of whoever sent the request, as far as it can be known.

    With no trusted proxy (the default) it is the socket address, and any
    X-Forwarded-For header is ignored: a caller could write anything there.

    With N trusted proxies, each one appends the address it received the request
    from, so the N-th entry from the right was written by the outermost trusted
    proxy and is the real client. Entries further left were supplied by the
    caller and are never used, so prepending fake addresses cannot change the
    result. A missing, short or malformed header falls back to the socket address.
    """
    hops = trusted_proxy_hops()
    if hops:
        headers = getattr(request, "headers", None) or {}
        # Every X-Forwarded-For line, in order: some proxies add a new header line
        # instead of appending to the existing one, and headers.get() would return
        # only the first line, which the caller wrote.
        getlist = getattr(headers, "getlist", None)
        lines = getlist("x-forwarded-for") if callable(getlist) else [headers.get("x-forwarded-for") or ""]
        forwarded = ",".join(line for line in lines if line)
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        if len(parts) >= hops:
            candidate = parts[-hops]
            try:
                return str(ipaddress.ip_address(candidate))
            except ValueError:
                pass
    return _socket_address(request)


# Kept for callers of the old private name.
_remote_address = client_address


class SlidingWindowLimiter:
    """
    In-process limit of `limit` events per `window_s` seconds per key. Thread-safe.
    Used where slowapi does not reach (the Gradio demo). `allow()` records the
    event only when it is allowed, so refused attempts do not extend a ban.
    """

    def __init__(self, limit: int, window_s: float, max_keys: int = 10_000):
        self.limit, self.window_s, self.max_keys = int(limit), float(window_s), int(max_keys)
        self._events: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            events = self._events.get(key)
            if events is None:
                if len(self._events) >= self.max_keys:
                    self._prune(now)
                    if len(self._events) >= self.max_keys:
                        return False  # table full of live keys: refuse rather than grow
                events = self._events[key] = deque()
            while events and now - events[0] >= self.window_s:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(now)
            return True

    def _prune(self, now: float) -> None:
        for key in [k for k, ev in self._events.items() if not ev or now - ev[-1] >= self.window_s]:
            del self._events[key]

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


def rate_key(request) -> str:
    """
    Whose budget a request spends.

    An authenticated request is counted against its tenant, so two tenants behind
    one address (a proxy, a NAT) have independent limits and one cannot exhaust
    the other's. The tenant is taken from the principal the auth dependency put
    on the request — never from a header, which a caller could set. A request
    with no principal is counted against its client address (`client_address`):
    the socket address, or with FIE_TRUSTED_PROXY_HOPS set, the address the
    outermost trusted proxy recorded. A forged X-Forwarded-For never counts.
    """
    principal = getattr(getattr(request, "state", None), "principal", None)
    tenant_id = getattr(principal, "tenant_id", None)
    if isinstance(tenant_id, str) and tenant_id:
        from app.security_events import tenant_ref
        return f"tenant:{tenant_ref(tenant_id)}"
    return client_address(request)


try:
    from slowapi import Limiter

    limiter: Limiter | None = Limiter(key_func=rate_key)
    available: bool = True
except ImportError:
    # slowapi is optional, but its absence is a real exposure rather than a
    # cosmetic degradation: every endpoint then serves UNLIMITED requests per
    # IP. Logged at WARNING with the consequence spelled out, because a public
    # deployment that silently lost rate limiting looks identical to a healthy
    # one until it is being abused.
    logger.warning(
        "degraded capability=rate_limiting impact='NO per-IP request limits — "
        "all endpoints are unthrottled' action='pip install slowapi'"
    )
    limiter = None
    available = False


def rate_limit(rate: str):
    def decorator(func):
        if available and limiter is not None:
            wrapped = limiter.limit(rate)(func)
            # slowapi's wrapper drops the original signature, so FastAPI misreads
            # Pydantic body params as required query params (every request → 422).
            # Restore the signature with annotations resolved (routes use
            # `from __future__ import annotations`, so they'd otherwise be strings
            # FastAPI can't evaluate in slowapi's module globals).
            try:
                wrapped.__signature__ = inspect.signature(func, eval_str=True)
            except (TypeError, ValueError):
                pass
            return wrapped
        return func
    return decorator
