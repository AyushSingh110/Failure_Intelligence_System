from __future__ import annotations
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager

# Load .env before any module-level
from dotenv import load_dotenv
load_dotenv()
from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.body_limit import BodySizeLimitMiddleware
from config import get_settings
from engine.logging_config import configure_logging, bind_request_id
# Logging must be configured before any other FIE import emits log records
configure_logging()
import logging
import os
logger = logging.getLogger("fie.server")

# Error tracking — strictly opt-in. Does nothing unless SENTRY_DSN is set,
# and degrades silently if sentry-sdk is not installed, so local development
# and existing deployments are unaffected.
_SENTRY_DSN = os.getenv("SENTRY_DSN", "")
if _SENTRY_DSN:
    try:
        import sentry_sdk
        sentry_sdk.init(
            dsn                      = _SENTRY_DSN,
            environment              = os.getenv("SENTRY_ENVIRONMENT", "production"),
            traces_sample_rate       = float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.1")),
            send_default_pii         = False,   # never ship prompts/user data to Sentry
        )
        logger.info("startup=sentry status=enabled")
    except ImportError:
        logger.warning("startup=sentry status=skipped reason=sentry-sdk not installed")
    except Exception as _sentry_exc:
        logger.warning("startup=sentry status=failed reason=%s", _sentry_exc)

#Route packages
from app.routes import router
from app.auth_routes import router as auth_router
from app.auth_guard import Principal, platform_admin_or_none, public

# Rate limiting
from app.limiter import limiter as _limiter, available as _rate_limiting_available
try:
    from slowapi.errors import RateLimitExceeded
    from slowapi import _rate_limit_exceeded_handler
except ImportError:
    # slowapi is optional. Without it the app runs UNRATE-LIMITED, which is a
    # real exposure for a public endpoint — hence warning, not debug.
    logger.warning(
        "startup=rate_limiting status=disabled reason='slowapi not installed' "
        "impact='no per-IP request limits'"
    )
    RateLimitExceeded = None  # type: ignore[assignment, misc]
    _rate_limit_exceeded_handler = None  # type: ignore[assignment]

settings = get_settings()

_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://localhost:3000,http://localhost:8000",
    ).split(",")
    if o.strip()
]


# ── Background warm-up ────────────────────────────────────────────────────────
#
# Model loading is lazy, so without an explicit warm-up the FIRST request pays
# it — roughly 10 s, against a 10 s layer deadline. That means a cold container's
# first real request is served with the PAIR layer marked degraded, i.e. with
# materially reduced recall, while still returning a confident-looking verdict.
#
# Warm-up runs in a background thread so the port starts accepting connections
# immediately (platform health checks do not wait for a transformer to load),
# and readiness is reported separately from liveness — see /health vs /ready.

# Set once warm-up finishes. Read by /ready.
_WARMUP_STATE: dict[str, object] = {"done": False, "detector": {}, "encoder": "pending"}


def _warm_models_in_background() -> None:
    """Preload the sentence encoder and every detector artifact. Never raises."""
    logger.info("background_task=warmup status=started")

    # Sentence encoder (shadow-ensemble / consistency scoring).
    try:
        from engine.encoder import get_encoder
        encoder = get_encoder()
        _ = encoder.encode("warmup")
        _WARMUP_STATE["encoder"] = "ready" if encoder.available else "degraded"
        if encoder.available:
            logger.info("background_task=warmup component=encoder status=ready backend=transformer")
        else:
            logger.warning(
                "background_task=warmup component=encoder status=unavailable "
                "backend=zero_vector_fallback"
            )
    except Exception as exc:
        _WARMUP_STATE["encoder"] = "failed"
        logger.error("background_task=warmup component=encoder status=failed error=%s", exc)

    # Adversarial detector (PAIR classifier, meta-classifier, layer pool).
    try:
        from fie.adversarial import warmup as _detector_warmup
        status = _detector_warmup()
        _WARMUP_STATE["detector"] = status
        if status.get("pair_classifier") != "ready":
            logger.warning(
                "background_task=warmup component=detector status=degraded detail=%s "
                "impact='reduced detection recall'", status,
            )
        else:
            logger.info("background_task=warmup component=detector status=ready detail=%s", status)
    except Exception as exc:
        # /ready and /health/deep are public: report the error's class, not its text.
        _WARMUP_STATE["detector"] = {"error": type(exc).__name__}
        logger.error("background_task=warmup component=detector status=failed error=%s", exc)

    _WARMUP_STATE["done"] = True
    logger.info("background_task=warmup status=complete")


# Startup security check

def enforce_startup_security() -> None:
    """
    Refuse to serve without a strong signing secret.

    A server that starts anyway would either accept tokens signed with a constant
    from the public source, or silently refuse every dashboard login. Neither is
    a state to discover in production, so startup fails instead.

    FIE_ALLOW_INSECURE_DEV_SECRET=1 lets a developer run locally without a
    secret. It is not a deployment option: it is logged as an error every start.
    """
    from app.auth import dev_secret_allowed, has_strong_secret
    from app.security_events import emit

    if has_strong_secret():
        return
    if dev_secret_allowed():
        emit("startup.insecure_secret", severity="error", outcome="allowed", reason="dev_switch")
        logger.error(
            "startup=security status=INSECURE reason='FIE_ALLOW_INSECURE_DEV_SECRET is set; "
            "session tokens are signed with a public constant. Never use this in production.'"
        )
        return
    raise RuntimeError(
        "JWT_SECRET_KEY is not set or is shorter than 32 characters. "
        "Set a strong random secret before starting the server."
    )


# Lifespan

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    enforce_startup_security()

    from storage.database import initialize_vault
    initialize_vault()

    try:
        from engine.fie_config import load_from_db
        load_from_db()
        logger.info("startup=fie_config status=loaded")
    except Exception as _cfg_exc:
        logger.warning("startup=fie_config status=skipped reason=%s", _cfg_exc)

    threading.Thread(
        target=_warm_models_in_background, name="fie-warmup", daemon=True,
    ).start()

    try:
        from fie.feedback_store import _load_confirmed_from_db
        threading.Thread(target=_load_confirmed_from_db, daemon=True).start()
        logger.info("startup=feedback_store status=loading")
    except Exception as _fb_exc:
        logger.warning("startup=feedback_store status=skipped reason=%s", _fb_exc)

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    # Release the detector's shared thread pool before the process exits.
    # Without this, the 16 worker threads are only reclaimed by the atexit hook,
    # which does not run on SIGKILL and can leave a container lingering past its
    # grace period during a rolling deploy.
    try:
        from fie.adversarial import shutdown_layer_pool
        shutdown_layer_pool(wait=False)
        logger.info("shutdown=layer_pool status=released")
    except Exception as _pool_exc:
        logger.warning("shutdown=layer_pool status=failed reason=%s", _pool_exc)

    from storage.database import flush_vault
    flush_vault()
    logger.info("shutdown=vault status=flushed")


# FastAPI application
app = FastAPI(
    title    = settings.app_name,
    version  = settings.app_version,
    debug    = settings.debug,
    lifespan = lifespan,
)

# Rate limiting
if _rate_limiting_available and _limiter is not None:
    app.state.limiter = _limiter
    if RateLimitExceeded and _rate_limit_exceeded_handler:
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Request body cap (WP-023): 413 above MAX_REQUEST_BODY_BYTES (default 1 MiB),
# checked as the body streams in. Added before CORS so that CORS wraps it and a
# browser can read the 413 instead of reporting a CORS failure.
app.add_middleware(BodySizeLimitMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = _ALLOWED_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["GET", "POST", "OPTIONS"],
    # No tenant header is offered: the tenant comes from the credential, never from the caller.
    allow_headers     = ["Authorization", "Content-Type", "X-Request-ID"],
)

app.include_router(router,      prefix="/api/v1")
app.include_router(auth_router, prefix="/api/v1")

# ── CSP route classification ──────────────────────────────────────────────────
# Paths that return JSON and are never rendered as a page. These keep the strict
# lockdown policy; everything else is treated as UI and gets a policy that
# actually permits a browser to render it.
_API_PREFIXES = ("/api/", "/health", "/ready", "/docs", "/redoc", "/openapi.json")


def _is_api_path(path: str) -> bool:
    return path.startswith(_API_PREFIXES)


# Who may embed the UI in an iframe. Hugging Face Spaces serves the app inside
# an iframe on huggingface.co, so it must be allowed or the Space shows
# "refused to connect" while reporting Running.
# Override with FRAME_ANCESTORS to host the UI elsewhere.
_FRAME_ANCESTORS = os.getenv(
    "FRAME_ANCESTORS",
    "'self' https://huggingface.co https://*.hf.space",
)


_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# Middleware: security headers + structured request logging
@app.middleware("http")
async def security_and_logging(request: Request, call_next):
    """
    Per-request middleware:
    1. Extract or generate a correlation ID (X-Request-ID header).
    2. Bind the ID to the logging ContextVar so every log line in this
       request carries `rid` automatically.
    3. Add production-grade security headers to every response.
    4. Log method, path, status, and latency at INFO level.
    """
    # A caller-supplied id is copied into logs and echoed back, so it is accepted
    # only in a bounded, plain form. Anything else is replaced.
    supplied = request.headers.get("X-Request-ID") or ""
    rid = supplied if _REQUEST_ID.match(supplied) else str(uuid.uuid4())[:8]
    request.state.request_id = rid
    start = time.perf_counter()

    with bind_request_id(rid):
        response = await call_next(request)

    elapsed = round((time.perf_counter() - start) * 1000, 1)

    # ── Security headers ──────────────────────────────────────────────────────
    # Applied to every response.
    response.headers["X-Request-ID"]              = rid
    response.headers["X-Content-Type-Options"]    = "nosniff"
    response.headers["Referrer-Policy"]           = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"]        = "geolocation=(), microphone=(), camera=()"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

    # CSP is split by route, because one policy cannot serve both surfaces.
    #
    # The API returns JSON: it loads no resources and must never be framed, so
    # `default-src 'none'; frame-ancestors 'none'` is exactly right.
    #
    # Applying that same policy to the HTML UI broke it twice over:
    #   - `default-src 'none'` blocked every script, stylesheet and font, so the
    #     page returned HTTP 200 and rendered blank. Status-code checks passed
    #     while the app was unusable — worth remembering when verifying a deploy.
    #   - `frame-ancestors 'none'` (and X-Frame-Options: DENY) blocked embedding,
    #     which is how Hugging Face Spaces serves the app. The Space reported
    #     "Running" while showing "refused to connect".
    if _is_api_path(request.url.path):
        response.headers["X-Frame-Options"]         = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; frame-ancestors 'none'"
        )
    else:
        # UI surface. Gradio needs inline scripts/styles and eval (it ships a
        # bundled SPA), plus blob:/data: for generated assets.
        #
        # X-Frame-Options is deliberately NOT set here: it has no working
        # allow-list form in modern browsers, and CSP frame-ancestors supersedes
        # it. Setting both would re-break the embed.
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob: https:; "
            "font-src 'self' data:; "
            "connect-src 'self' https://api.gradio.app https://huggingface.co; "
            "worker-src 'self' blob:; "
            f"frame-ancestors {_FRAME_ANCESTORS}"
        )

    if request.url.path not in ("/health", "/"):
        logger.info(
            "rid=%s method=%s path=%s status=%d latency_ms=%.1f",
            rid, request.method, request.url.path, response.status_code, elapsed,
        )

    return response


#Root endpoints
@app.get("/", dependencies=[Depends(public)])
def root() -> dict[str, str]:
    return {
        "system":  settings.app_name,
        "version": settings.app_version,
        "status":  "operational",
    }

@app.get("/health", dependencies=[Depends(public)])
def health() -> dict:
    """
    LIVENESS probe. "Is this process alive and able to serve?"

    Deliberately cheap and dependency-light: it makes no network calls and never
    triggers a model load. A liveness probe that touches slow dependencies will
    eventually time out under load and get the container killed — turning a
    partial outage into a restart loop. Use /ready for "should traffic come
    here?" and /health/deep for on-call diagnosis.
    """
    from storage import database as _db_module
    db_ok = not _db_module._fallback_mode and _db_module._db is not None
    components = {
        "api":      "ok",
        "database": "ok" if db_ok else "degraded",
    }
    overall = "healthy" if all(v == "ok" for v in components.values()) else "degraded"
    return {
        "status":     overall,
        "version":    settings.app_version,
        "components": components,
    }


@app.get("/ready", dependencies=[Depends(public)])
def ready(response: Response) -> dict:
    """
    READINESS probe. "Should this instance receive traffic yet?"

    Returns 503 until background warm-up finishes. This is the endpoint a load
    balancer or `gcloud run deploy` health check should watch: routing traffic
    to a cold instance means the first users get scanned by a pipeline whose
    main classifier has not loaded, and the guard reports a confident verdict
    produced with reduced coverage.

    Separating this from /health is what makes a zero-downtime rolling deploy
    possible — the old instance keeps serving until the new one is genuinely
    warm, not merely running.
    """
    detector = _WARMUP_STATE.get("detector") or {}
    is_ready = bool(_WARMUP_STATE.get("done"))

    if not is_ready:
        response.status_code = 503

    return {
        "ready":    is_ready,
        "encoder":  _WARMUP_STATE.get("encoder"),
        "detector": detector,
        "version":  settings.app_version,
    }


@app.get("/health/deep", dependencies=[Depends(public)])
def health_deep(admin: Principal | None = Depends(platform_admin_or_none)) -> dict:
    """
    Deep health check — per-component status.

    Public, with the same response shape for everyone. What differs is the depth:

      anonymous / tenant  no outbound provider call is made on their behalf, and a
                          failing component reports the error's class, not its text
      platform admin      the provider is actively probed and error text is included

    An open endpoint that spends provider quota on every hit, and prints internal
    exception text, is a cost and an information leak for no operational gain.
    """
    import time as _time
    results: dict = {}
    detailed = admin is not None

    def _error(exc: Exception) -> str:
        return str(exc)[:120] if detailed else type(exc).__name__

    # MongoDB
    try:
        from storage import database as _db_module
        t0 = _time.time()
        if _db_module._db is not None:
            _db_module._db.command("ping")
            results["mongodb"] = {"status": "ok", "latency_ms": round((_time.time() - t0) * 1000, 1)}
        else:
            results["mongodb"] = {"status": "degraded", "error": "not connected"}
    except Exception as exc:
        logger.warning("health_deep: mongodb ping failed: %s", type(exc).__name__)
        results["mongodb"] = {"status": "down", "error": _error(exc)}

    # Groq
    try:
        from engine.groq_service import GROQ_FAST_MODEL, get_groq_service
        t0   = _time.time()
        groq = get_groq_service()
        if groq and groq._api_key:
            if detailed:
                r = groq._call_single_model(GROQ_FAST_MODEL, "Say ok", max_tokens=5)
                if r.success:
                    results["groq"] = {"status": "ok", "latency_ms": r.latency_ms}
                else:
                    results["groq"] = {"status": "degraded", "error": r.error[:120]}
            else:
                # Configured, not probed: no provider call for an unauthenticated request.
                results["groq"] = {"status": "configured"}
        else:
            results["groq"] = {"status": "not_configured"}
    except Exception as exc:
        logger.warning("health_deep: groq probe failed: %s", type(exc).__name__)
        results["groq"] = {"status": "down", "error": _error(exc)}

    # FAISS adversarial-pattern index.
    # An empty index is NOT a failure: it is the correct state for a fresh
    # deployment that has not yet recorded any confirmed attacks. Report it as
    # "empty" rather than "degraded" so a normal cold start does not look broken.
    try:
        from engine.archetypes.registry import adversarial_registry
        size = adversarial_registry.size
        results["faiss"] = {
            "status":  "ok" if size > 0 else "empty",
            "vectors": size,
            "note":    None if size > 0 else "no confirmed attack patterns recorded yet",
        }
    except Exception as exc:
        logger.warning("health_deep: faiss probe failed: %s", type(exc).__name__)
        results["faiss"] = {"status": "down", "error": _error(exc)}

    # Sentence encoder
    try:
        from engine.encoder import get_encoder
        encoder = get_encoder()
        results["encoder"] = {
            "status":  "ok" if encoder.available else "degraded",
            "backend": "transformer" if encoder.available else "ngram_fallback",
        }
    except Exception as exc:
        logger.warning("health_deep: encoder probe failed: %s", type(exc).__name__)
        results["encoder"] = {"status": "down", "error": _error(exc)}

    # XGBoost failure classifier.
    # Uses status(), which triggers the lazy load first. Reading the module
    # global directly reported "degraded" on a healthy server until something
    # happened to warm it — a false alarm on every fresh deploy.
    try:
        from engine.failure_classifier import status as _clf_status
        results["xgboost"] = _clf_status()
    except Exception as exc:
        logger.warning("health_deep: xgboost probe failed: %s", type(exc).__name__)
        results["xgboost"] = {"status": "down", "error": _error(exc)}

    # Adversarial detector — the guard itself. Reported last because it is the
    # component whose degradation is least visible from the outside: a scan with
    # PAIR unloaded still returns 200 with a confident-looking verdict, so this
    # is the only place an operator can see recall has silently dropped.
    try:
        from fie.adversarial import classifier_state as _classifier_state
        from fie.adversarial import health as _detector_health
        det = _detector_health()   # non-blocking; never triggers a model load
        pair_ok = det["pair_classifier"]["loaded"]
        if det["pair_classifier"].get("error"):
            # The loader's error text names a local directory, and this endpoint
            # is public. Report the fixed state code; the text stays in the log.
            det["pair_classifier"]["error"] = _classifier_state()
        results["detector"] = {
            "status":  "ok" if pair_ok else "degraded",
            "mode":    "full_pipeline" if pair_ok else "reduced_recall",
            "detail":  det,
            "warmup":  _WARMUP_STATE.get("detector"),
        }
    except Exception as exc:
        logger.warning("health_deep: detector probe failed: %s", type(exc).__name__)
        results["detector"] = {"status": "down", "error": _error(exc)}

    # "empty" and "not_configured" are HEALTHY states, not faults: an empty
    # attack-pattern index and an unconfigured optional provider are both
    # correct for a fresh deployment. Counting them as degraded made a
    # perfectly healthy server advertise "degraded" on a public endpoint.
    _OK_STATES = {"ok", "empty", "not_configured", "configured"}
    overall = (
        "healthy"  if all(v.get("status") in _OK_STATES for v in results.values()) else
        "degraded" if any(v.get("status") in _OK_STATES | {"degraded"} for v in results.values()) else
        "down"
    )
    return {
        "status":     overall,
        "version":    settings.app_version,
        "components": results,
    }
