from __future__ import annotations

import hashlib
import logging
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ── Response cache ────────────────────────────────────────────────────────────
# Caches Groq responses for 1 hour, per tenant.
#
# The key covers the tenant, the model, the system message and the prompt. An
# entry is therefore never served to another tenant, and never served for a
# request that sent a different system message — the monitor path puts a fresh
# canary token there, and an answer generated under another canary cannot answer
# this request's canary check.
#
# A call that passes no TenantScope is not cached at all: no read, no write.

_CACHE_TTL_SECONDS = 3600  # 1 hour

_response_cache: dict[str, tuple[GroqModelResponse, float]] = {}  # key → (resp, ts)
_cache_lock = threading.Lock()


def _cache_key(model_name: str, prompt: str, tenant_id: str, system_message: Optional[str] = None) -> str:
    digest = hashlib.sha256()
    for part in (tenant_id, model_name, hashlib.sha256((system_message or "").encode()).hexdigest(), prompt):
        digest.update(part.encode("utf-8", errors="replace"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _scope_tenant(cache_scope) -> Optional[str]:
    """The tenant of a TenantScope, or None — in which case the call is not cached."""
    if cache_scope is None:
        return None
    try:
        from app.tenancy import tenant_of
        return tenant_of(cache_scope)
    except Exception:   # pragma: no cover - defensive
        return None


def _get_cached(
    model_name: str, prompt: str, tenant_id: Optional[str], system_message: Optional[str] = None,
) -> Optional["GroqModelResponse"]:
    if not tenant_id:
        return None
    key = _cache_key(model_name, prompt, tenant_id, system_message)
    with _cache_lock:
        entry = _response_cache.get(key)
        if entry and (time.time() - entry[1]) < _CACHE_TTL_SECONDS:
            return entry[0]
        if entry:
            del _response_cache[key]
    return None


def _set_cached(
    model_name: str, prompt: str, response: "GroqModelResponse",
    tenant_id: Optional[str], system_message: Optional[str] = None,
) -> None:
    if not tenant_id:
        return
    key = _cache_key(model_name, prompt, tenant_id, system_message)
    with _cache_lock:
        _response_cache[key] = (response, time.time())
        # Evict entries older than TTL to keep memory bounded (max ~500 entries)
        if len(_response_cache) > 500:
            cutoff = time.time() - _CACHE_TTL_SECONDS
            stale = [k for k, (_, ts) in _response_cache.items() if ts < cutoff]
            for k in stale:
                del _response_cache[k]


@dataclass
class GroqModelResponse:
    """
    Single model response.
    """
    model_name:        str
    output_text:       str   = ""
    success:           bool  = False
    latency_ms:        float = 0.0
    error:             str   = ""
    # additions — confidence signal from the model
    model_confidence:  str   = "MEDIUM"   # "HIGH" | "MEDIUM" | "LOW"
    confidence_weight: float = 2.0        # HIGH=3, MEDIUM=2, LOW=1
    # Phase 0 instrumentation — token usage reported by the Groq API.
    # Carried on the response so cache replays can report the original cost.
    input_tokens:      int   = 0
    output_tokens:     int   = 0


# Diverse model families to reduce correlated failure.
# Fallback options provided for any model that fails
# Two of the three are from one family (GPT-OSS), so they are more likely to share
# a mistake than the Llama / GPT-OSS / Qwen set they replaced (D-067).
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
GROQ_FAST_MODEL = "openai/gpt-oss-20b"

# Retired name → current model. Applied to every request, so a server whose saved
# settings still hold an old name keeps working. The three names of the previous
# default set map to three different models, which keeps three votes.
_MODEL_ALIASES = {
    "llama-3.3-70b-versatile":       "openai/gpt-oss-20b",
    "llama-3.1-8b-instant":          "openai/gpt-oss-20b",
    "mixtral-8x7b-32768":            "openai/gpt-oss-20b",
    "gemma2-9b-it":                  "openai/gpt-oss-20b",
    "llama3-8b-8192":                "openai/gpt-oss-20b",
    "llama-3.2-3b-preview":          "openai/gpt-oss-20b",
    "deepseek-r1-distill-llama-70b": "openai/gpt-oss-120b",
    "qwen/qwen3-32b":                "qwen/qwen3.8-27b",
    "qwen-qwq-32b":                  "qwen/qwen3.8-27b",
}

# These models reason before they answer, and the reasoning counts against
# max_tokens: with a short limit the answer comes back empty. GPT-OSS cannot switch
# reasoning off, so it runs at "low" with extra room. Qwen can switch it off.
_REASONING_HEADROOM_TOKENS = 512


def resolve_model(model_name: str) -> str:
    """The model to request for a configured name, replacing retired ones."""
    return _MODEL_ALIASES.get(model_name, model_name)


def request_options(model_name: str, max_tokens: int) -> dict:
    """Request fields that leave `max_tokens` available for the answer itself."""
    if model_name in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        return {"max_tokens": max_tokens + _REASONING_HEADROOM_TOKENS, "reasoning_effort": "low"}
    if model_name == "qwen/qwen3.8-27b":
        return {"max_tokens": max_tokens, "reasoning_effort": "none"}
    return {"max_tokens": max_tokens}


#Suffix appended to each prompt in fan_out_with_confidence().
# ask the model to rate its own certainty so we can weight its vote.
_CONFIDENCE_SUFFIX = (
    "\n\n---\nAfter your answer add exactly one line in this format:\n"
    "CONFIDENCE: HIGH\n"
    "or CONFIDENCE: MEDIUM\n"
    "or CONFIDENCE: LOW\n"
    "Rate HIGH if you are very sure, MEDIUM if somewhat sure, LOW if uncertain."
)

_CONFIDENCE_WEIGHTS = {"HIGH": 3.0, "MEDIUM": 2.0, "LOW": 1.0}

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqService:
    """
    Groq API se multiple shadow models call karta hai parallel mein.
    """

    def __init__(
        self,
        api_key:         str,
        models:          list[str] = None,
        timeout_seconds: int       = 30,
    ) -> None:
        self._api_key  = api_key
        self._models   = self._normalize_models(models or GROQ_MODELS)
        self._timeout  = timeout_seconds

        # Session with auth header — created once, reused for all calls
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        })

    @staticmethod
    def _normalize_models(models: list[str]) -> list[str]:
        normalized: list[str] = []

        for model_name in models:
            resolved_name = resolve_model(model_name)
            if resolved_name != model_name:
                logger.warning(
                    "Remapping deprecated Groq model '%s' to '%s'",
                    model_name,
                    resolved_name,
                )
            if resolved_name not in normalized:
                normalized.append(resolved_name)

        return normalized or GROQ_MODELS

    def _call_single_model(
        self,
        model_name:     str,
        prompt:         str,
        *,
        system_message: Optional[str] = None,
        max_tokens:     int           = 500,
        temperature:    float         = 0.1,
        _retries:       int           = 2,
        cache_scope                   = None,
    ) -> GroqModelResponse:
        """
        Calls one Groq model with retry + response cache.
        - Checks cache first (1-hour TTL) to avoid redundant API calls.
        - Retries up to _retries times on 429 with exponential backoff.
        - system_message is injected as system role (canary exfiltration detection).
        - cache_scope is the caller's TenantScope. Without it nothing is cached.
        - A retired model name is replaced; an empty answer is reported as a failure.
        """
        model_name   = resolve_model(model_name)
        cache_tenant = _scope_tenant(cache_scope)
        # Cache hit — skip API call entirely
        cached = _get_cached(model_name, prompt, cache_tenant, system_message)
        if cached:
            logger.debug("Groq %s: cache hit", model_name)
            try:
                from engine import instrumentation as _instr
                _instr.record_groq_call(
                    model_name, cached.input_tokens, cached.output_tokens,
                    latency_ms=0.0, cached=True,
                )
            except Exception as exc:
                logger.warning(
                    "degraded capability=groq_shadow_model impact='one shadow model missing from the ensemble; consensus is weaker' "
                    "reason=%s: %s", type(exc).__name__, exc,
                )
            return cached

        start = time.time()

        messages: list[dict] = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        attempt = 0
        while True:
            try:
                response = self._session.post(
                    GROQ_API_URL,
                    json={
                        "model":       model_name,
                        "messages":    messages,
                        "temperature": temperature,
                        **request_options(model_name, max_tokens),
                    },
                    timeout=self._timeout,
                )
                response.raise_for_status()

                data        = response.json()
                output_text = (data["choices"][0]["message"]["content"] or "").strip()
                latency_ms  = round((time.time() - start) * 1000, 1)
                if not output_text:
                    logger.warning("Groq model %s returned an empty answer", model_name)
                    return GroqModelResponse(
                        model_name = model_name,
                        success    = False,
                        error      = "Empty answer from the model",
                        latency_ms = latency_ms,
                    )

                usage       = data.get("usage") or {}
                in_tok      = int(usage.get("prompt_tokens", 0) or 0)
                out_tok     = int(usage.get("completion_tokens", 0) or 0)

                logger.debug(
                    "Groq %s responded in %.0fms: %s...",
                    model_name, latency_ms, output_text[:60],
                )

                result = GroqModelResponse(
                    model_name    = model_name,
                    output_text   = output_text,
                    success       = True,
                    latency_ms    = latency_ms,
                    input_tokens  = in_tok,
                    output_tokens = out_tok,
                )
                _set_cached(model_name, prompt, result, cache_tenant, system_message)
                try:
                    from engine import instrumentation as _instr
                    _instr.record_groq_call(
                        model_name, in_tok, out_tok, latency_ms=latency_ms, cached=False,
                    )
                except Exception as exc:
                    logger.warning(
                        "degraded capability=groq_shadow_model impact='one shadow model missing from the ensemble; consensus is weaker' "
                        "reason=%s: %s", type(exc).__name__, exc,
                    )
                return result

            except requests.exceptions.Timeout:
                logger.warning("Groq model %s timed out after %ds", model_name, self._timeout)
                return GroqModelResponse(
                    model_name = model_name,
                    success    = False,
                    error      = f"Timeout after {self._timeout}s",
                    latency_ms = round((time.time() - start) * 1000, 1),
                )

            except requests.exceptions.HTTPError as exc:
                if exc.response.status_code == 429 and attempt < _retries:
                    # Exponential backoff: 2s, 4s
                    wait = 2 ** (attempt + 1)
                    logger.warning(
                        "Groq rate limit on %s — retry %d/%d in %ds",
                        model_name, attempt + 1, _retries, wait,
                    )
                    time.sleep(wait)
                    attempt += 1
                    continue

                if exc.response.status_code == 429:
                    logger.warning("Groq rate limit hit for model %s (retries exhausted)", model_name)
                    error = "Rate limit exceeded — retries exhausted"
                    try:
                        from engine import instrumentation as _instr
                        _instr.record_rate_limit()
                    except Exception as exc:
                        logger.warning(
                            "degraded capability=groq_shadow_model impact='one shadow model missing from the ensemble; consensus is weaker' "
                            "reason=%s: %s", type(exc).__name__, exc,
                        )
                else:
                    response_text = ""
                    try:
                        response_text = exc.response.text
                    except Exception as exc:
                        logger.warning(
                            "degraded capability=groq_shadow_model impact='one shadow model missing from the ensemble; consensus is weaker' "
                            "reason=%s: %s", type(exc).__name__, exc,
                        )
                        response_text = ""
                    error = str(exc) if not response_text else f"{exc} | {response_text}"
                return GroqModelResponse(
                    model_name = model_name,
                    success    = False,
                    error      = error,
                    latency_ms = round((time.time() - start) * 1000, 1),
                )

            except Exception as exc:
                logger.error("Groq model %s error: %s", model_name, exc)
                return GroqModelResponse(
                    model_name = model_name,
                    success    = False,
                    error      = str(exc),
                    latency_ms = round((time.time() - start) * 1000, 1),
                )

    def fan_out(
        self,
        prompt:         str,
        system_message: Optional[str] = None,
        cache_scope                   = None,
    ) -> list[GroqModelResponse]:
        """
        Returns list of GroqModelResponse sorted by model name.
        """
        results: list[GroqModelResponse] = []

        with ThreadPoolExecutor(max_workers=len(self._models)) as executor:
            futures = {
                executor.submit(
                    self._call_single_model, model, prompt,
                    system_message=system_message,
                    cache_scope=cache_scope,
                ): model
                for model in self._models
            }

            for future in as_completed(futures):
                result = future.result()
                results.append(result)

                if result.success:
                    logger.info(
                        "Groq %s: %.0fms | %s...",
                        result.model_name,
                        result.latency_ms,
                        result.output_text[:50],
                    )
                else:
                    logger.warning(
                        "Groq %s failed: %s",
                        result.model_name,
                        result.error,
                    )

        # Sort by model name for consistent ordering
        results.sort(key=lambda r: r.model_name)
        return results

    def complete(
        self,
        prompt: str,
        *,
        model_name: Optional[str] = None,
        max_tokens: int = 300,
        temperature: float = 0.1,
        cache_scope=None,
    ) -> GroqModelResponse:
        """
        Run a single grounded completion through one Groq model.
        Used by focused workflows like RAG verification/fallback.
        """
        target_model = model_name or self._models[0]
        return self._call_single_model(
            target_model,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            cache_scope=cache_scope,
        )

    # Confidence-signal helpers

    @staticmethod
    def _parse_confidence(raw_text: str) -> tuple[str, str]:
        """
        Strips the CONFIDENCE line from model output and returns
        (cleaned_output, confidence_level).
        Model is asked to append "CONFIDENCE: HIGH/MEDIUM/LOW" on
        a new line. This method finds that line, extracts the level,
        and removes it from the output text so the caller gets a
        clean answer.
        Returns ("MEDIUM", cleaned_text) if no CONFIDENCE line found.
        """
        lines = raw_text.strip().split("\n")
        confidence = "MEDIUM"
        clean_lines = []

        for line in reversed(lines):
            stripped = line.strip().upper()
            if stripped.startswith("CONFIDENCE:"):
                level = stripped.replace("CONFIDENCE:", "").strip()
                if level in ("HIGH", "MEDIUM", "LOW"):
                    confidence = level
                # Do not add this line to clean output
                continue
            clean_lines.insert(0, line)

        cleaned = "\n".join(clean_lines).strip()
        return confidence, cleaned

    def fan_out_with_confidence(
        self,
        prompt:         str,
        system_message: Optional[str] = None,
        cache_scope                   = None,
    ) -> list[GroqModelResponse]:
        """
        Appends a confidence-request suffix to the prompt so each shadow model
        rates its own certainty. Pass system_message to inject a canary token
        into the shadow models' system prompt for exfiltration detection.
        """
        confidenced_prompt = prompt + _CONFIDENCE_SUFFIX
        raw_results = self.fan_out(
            confidenced_prompt, system_message=system_message, cache_scope=cache_scope,
        )

        enriched: list[GroqModelResponse] = []
        for r in raw_results:
            if r.success and r.output_text:
                level, cleaned = self._parse_confidence(r.output_text)
                weight = _CONFIDENCE_WEIGHTS.get(level, 2.0)
                enriched.append(GroqModelResponse(
                    model_name        = r.model_name,
                    output_text       = cleaned,
                    success           = r.success,
                    latency_ms        = r.latency_ms,
                    error             = r.error,
                    model_confidence  = level,
                    confidence_weight = weight,
                    input_tokens      = r.input_tokens,
                    output_tokens     = r.output_tokens,
                ))
            else:
                enriched.append(r)  # failed response — keep as-is

        logger.info(
            "fan_out_with_confidence: %d responses | confidences=%s",
            len([r for r in enriched if r.success]),
            [r.model_confidence for r in enriched if r.success],
        )
        return enriched

    def is_available(self) -> bool:
        """
        Groq API reachable? Simple health check.
        """
        if not self._api_key:
            return False

        try:
            # Quick test with fastest model
            result = self._call_single_model(
                GROQ_FAST_MODEL,
                "Say 'ok' in one word.",
            )
            return result.success
        except Exception as exc:
            logger.warning(
                "degraded capability=groq_health impact='treated as unavailable; hallucination monitoring is skipped' "
                "reason=%s: %s", type(exc).__name__, exc,
            )
            return False


# Singleton instance
# Created once when module loads, reused for all requests
_groq_service_instance: Optional[GroqService] = None

def get_groq_service() -> Optional[GroqService]:
    global _groq_service_instance

    if _groq_service_instance is None:
        try:
            from config import get_settings
            settings = get_settings()

            if not settings.groq_api_key:
                logger.warning(
                    "GROQ_API_KEY not set in config. "
                    "Add GROQ_API_KEY to your .env file."
                )
                return None

            _groq_service_instance = GroqService(
                api_key         = settings.groq_api_key,
                models          = settings.groq_models,
                timeout_seconds = settings.groq_timeout_seconds,
            )
            logger.info(
                "GroqService initialized with models: %s",
                _groq_service_instance._models,
            )

        except Exception as exc:
            logger.error("Failed to initialize GroqService: %s", exc)
            return None

    return _groq_service_instance
