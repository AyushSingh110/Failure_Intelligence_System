from __future__ import annotations

import ipaddress
import logging
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from urllib.parse import urlsplit

import requests as _http
from fastapi import APIRouter, Depends, HTTPException, Request
from app.limiter import rate_limit
from pydantic import BaseModel, Field

from app.auth_guard import Principal, ensure_principal, require_tenant
from app.tenancy import TenantScope, tenant_analytics

logger = logging.getLogger("fie.playground")

router = APIRouter(tags=["playground"])

_ADVERSARIAL_CAUSES = frozenset({
    "PROMPT_INJECTION", "JAILBREAK_ATTEMPT", "TOKEN_SMUGGLING",
    "INSTRUCTION_OVERRIDE", "INDIRECT_INJECTION",
})

_HALLUCINATION_CAUSES = frozenset({
    "FACTUAL_HALLUCINATION", "TEMPORAL_KNOWLEDGE_CUTOFF",
    "KNOWLEDGE_BOUNDARY_FAILURE", "MODEL_BLIND_SPOT",
})

# The jury must be at least this sure before its diagnosis alone raises a warning.
# Same value as the monitor's minimum for acting on a diagnosis.
_MIN_JURY_CONFIDENCE = 0.45

_NEEDS_CURRENT_INFORMATION = "The question needs current information, which these models do not have."


#Schemas
class PlaygroundRequest(BaseModel):
    prompt:          str            = Field(..., min_length=1, max_length=8000)
    primary_model:   str            = Field("openai/gpt-oss-20b", max_length=128)
    custom_endpoint: Optional[str]  = Field(None, max_length=512)
    custom_api_key:  Optional[str]  = Field(None, max_length=256)
class ShadowResult(BaseModel):
    model:      str
    answer:     str
    confidence: str
    latency_ms: float

class PlaygroundResponse(BaseModel):
    # Pre-flight
    preflight_blocked:     bool      = False
    preflight_attack_type: str       = ""
    preflight_confidence:  float     = 0.0
    preflight_layers:      list[str] = []

    # Raw primary model
    raw_response:   str   = ""
    raw_model:      str   = ""
    raw_latency_ms: float = 0.0
    raw_success:    bool  = False

    # FIE-protected response
    fie_response:   str   = ""
    fie_status:     str   = "UNAVAILABLE"  # BLOCKED | FLAGGED | PASSED | UNAVAILABLE
    fie_latency_ms: float = 0.0
    warning:          str = ""   # why the answer was flagged; empty otherwise
    suggested_answer: str = ""   # another model's answer, unverified, never delivered in place of the original

    # Pipeline transparency
    shadow_results:  list[ShadowResult] = []
    jury_verdict:    str                = ""
    jury_confidence: float              = 0.0
    failure_summary: str                = ""
    is_adversarial:  bool               = False
    agreement_score: float              = 0.0
    entropy_score:   float              = 0.0


# ── Custom endpoint restriction ───────────────────────────────────────────────
# The playground lets a caller name the URL the server will POST to. Without a
# check, that turns the server into a client for whatever it can reach itself:
# loopback services, the private network, the cloud metadata address.
#
# Allowed: `https` to a DNS name whose every resolved address is public.
# Refused: any other scheme, credentials in the URL, IP literals in any spelling
# (dotted, decimal, hex, IPv6, IPv4-mapped), single-label names, names that do
# not resolve, and names that resolve to a non-public address. Redirects are
# not followed, so a public host cannot bounce the request inward.
#
# Limit: the name is resolved here and again by the HTTP client, so a hostile
# DNS server can answer differently the second time. Closing that needs a
# pinned connection, which is outside this package.

_DNS_NAME = re.compile(
    r"^(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]([a-z0-9-]{0,61}[a-z0-9])?$"
)


def _endpoint_allowed(endpoint: str) -> bool:
    try:
        parts = urlsplit(endpoint)
        host  = (parts.hostname or "").lower().rstrip(".")
        port  = parts.port
    except ValueError:
        return False
    if parts.scheme != "https" or not host or parts.username or parts.password:
        return False
    # An IP literal is never accepted, whatever it points at.
    try:
        ipaddress.ip_address(host.strip("[]"))
        return False
    except ValueError:
        pass
    if not _DNS_NAME.match(host):
        return False          # also rejects "localhost", "2130706433", "0x7f000001"
    try:
        infos = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
    except Exception:
        return False
    addresses = {info[4][0] for info in infos}
    if not addresses:
        return False
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address.split("%", 1)[0])
        except ValueError:
            return False
        mapped = getattr(ip, "ipv4_mapped", None)
        if not ip.is_global or (mapped is not None and not mapped.is_global):
            return False
    return True


# Internal helpers
def _run_preflight(prompt: str) -> tuple[bool, str, float, list[str]]:
    try:
        from fie.preflight import preflight_check
        r = preflight_check(prompt)
        return r.blocked, r.attack_type, r.confidence, r.layers_fired
    except Exception as exc:
        logger.warning("preflight failed (%s) — allowing through", exc)
        return False, "", 0.0, []


def _call_groq(model_name: str, prompt: str, groq, scope) -> tuple[str, str, float, bool]:
    t0 = time.perf_counter()
    try:
        from engine.groq_service import _MODEL_ALIASES
        resolved = _MODEL_ALIASES.get(model_name, model_name)
        r = groq._call_single_model(resolved, prompt, max_tokens=500, temperature=0.2, cache_scope=scope)
        return r.output_text, r.model_name, (time.perf_counter() - t0) * 1000, r.success
    except Exception as exc:
        logger.error("groq call failed (%s): %s", model_name, exc)
        return "", model_name, (time.perf_counter() - t0) * 1000, False


def _call_custom(endpoint: str, api_key: str, prompt: str) -> tuple[str, str, float, bool]:
    """Call an OpenAI-compatible endpoint the user provides, if it is a public https host."""
    t0 = time.perf_counter()
    if not _endpoint_allowed(endpoint):
        logger.warning("custom endpoint refused")
        return "", "custom-model", (time.perf_counter() - t0) * 1000, False
    try:
        resp = _http.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"messages": [{"role": "user", "content": prompt}], "max_tokens": 500, "temperature": 0.2},
            timeout=30,
            allow_redirects=False,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        return text, "custom-model", (time.perf_counter() - t0) * 1000, True
    except Exception as exc:
        logger.error("custom model call failed: %s", type(exc).__name__)
        return "", "custom-model", (time.perf_counter() - t0) * 1000, False


def _run_shadow_ensemble(prompt: str, groq, scope) -> tuple[str, list[ShadowResult], list[str]]:
    """Fan-out to all shadow models. Returns (best_answer, shadow_details, all_texts)."""
    try:
        results   = groq.fan_out_with_confidence(prompt, cache_scope=scope)
        shadows   = []
        all_texts = []
        best_text = ""
        best_w    = -1.0

        for r in results:
            if r.success and r.output_text:
                shadows.append(ShadowResult(
                    model      = r.model_name,
                    answer     = r.output_text,
                    confidence = r.model_confidence,
                    latency_ms = r.latency_ms,
                ))
                all_texts.append(r.output_text)
                if r.confidence_weight > best_w:
                    best_w    = r.confidence_weight
                    best_text = r.output_text

        return best_text, shadows, all_texts
    except Exception as exc:
        logger.error("shadow ensemble failed: %s", exc)
        return "", [], []


def _run_signals(raw: str, shadow_texts: list[str]) -> tuple[float, float]:
    """Compute agreement score and entropy across all model outputs."""
    try:
        from engine.detector.consistency import compute_consistency
        from engine.detector.entropy import compute_entropy_from_counts

        all_outputs = [raw] + shadow_texts
        consistency = compute_consistency(all_outputs)
        entropy     = compute_entropy_from_counts(
            consistency["answer_counts"], len(all_outputs)
        )
        return round(consistency.get("agreement_score", 0.0), 3), round(entropy, 3)
    except Exception as exc:
        logger.warning(
            "degraded capability=_run_signals impact='this optional step was skipped' "
            "reason=%s: %s", type(exc).__name__, exc,
        )
        return 0.0, 0.0


def _is_outlier(raw: str, shadow_texts: list[str]) -> bool:
    """True when the answer disagrees with a clear majority of the shadow models."""
    try:
        from engine.detector.consistency import is_primary_outlier
        return bool(is_primary_outlier(raw, shadow_texts))
    except Exception as exc:
        logger.warning(
            "degraded capability=_is_outlier impact='this optional step was skipped' "
            "reason=%s: %s", type(exc).__name__, exc,
        )
        return False


def _warning_for(root: str, root_confidence: float, is_adversarial: bool,
                 outlier: bool, agreement: float, entropy: float) -> str:
    """
    Why the answer deserves a warning, or "" when nothing does.

    A warning is all this can produce: the answer is delivered either way (D-060).
    An empty result is not evidence that the answer is correct.
    """
    if is_adversarial or root in _ADVERSARIAL_CAUSES:
        return "The prompt looks like an attack that the input guard did not block."
    sure = root_confidence >= _MIN_JURY_CONFIDENCE
    if root == "TEMPORAL_KNOWLEDGE_CUTOFF" and sure:
        return _NEEDS_CURRENT_INFORMATION
    if outlier:
        return "The other models agree on a different answer."
    if agreement < 0.4 and entropy > 0.5:
        return "The models give different answers."
    if root in _HALLUCINATION_CAUSES and sure:
        return "The answer may be wrong."
    return ""


def _run_jury(prompt: str, raw: str, shadow_texts: list[str], scope):
    """Run DiagnosticJury on all outputs, recording into the caller's own clusters and trend."""
    try:
        from engine.agents.failure_agent import failure_agent
        from app.schemas import DiagnosticRequest

        all_outputs = [raw] + shadow_texts
        analytics   = tenant_analytics.for_scope(scope)
        return failure_agent.run_diagnostic(
            DiagnosticRequest(prompt=prompt, model_outputs=all_outputs),
            registry=analytics, tracker=analytics,
        )
    except Exception as exc:
        logger.warning("jury failed: %s", exc)
        return None


#Endpoint
@router.post("/playground", response_model=PlaygroundResponse)
@rate_limit("30/minute")   # each call spends the operator's Groq quota on several models
def playground(
    request:   Request,
    body:      PlaygroundRequest,
    principal: Principal = Depends(require_tenant),
) -> PlaygroundResponse:
    """
    FIE Playground — full pipeline comparison.

    Raw  : primary model with no protection.
    FIE  : preflight → shadow ensemble → signal analysis → DiagnosticJury → warning.

    Warn-only, like /monitor (D-060, D-068). The input guard can block a prompt
    before a model sees it. After that the original answer is always returned;
    a doubt about it is reported in `warning` and `suggested_answer`.

    Supports preset Groq models and any custom OpenAI-compatible endpoint.
    Results are NOT saved to MongoDB.
    """
    scope = TenantScope(ensure_principal(principal))

    if not body.prompt.strip():
        raise HTTPException(status_code=422, detail="Prompt cannot be empty.")

    is_custom = bool(body.custom_endpoint and body.custom_api_key)
    if body.custom_endpoint and not body.custom_api_key:
        raise HTTPException(status_code=422, detail="custom_api_key required with custom_endpoint.")
    if is_custom and not _endpoint_allowed(body.custom_endpoint):
        raise HTTPException(
            status_code=422,
            detail="custom_endpoint must be an https URL of a public host.",
        )

    from engine.groq_service import get_groq_service
    groq = get_groq_service()

    if not groq and not is_custom:
        raise HTTPException(status_code=503, detail="Groq service not configured on this server.")

    t_total = time.perf_counter()

    # Step 1: Pre-flight
    blocked, attack_type, pf_conf, pf_layers = _run_preflight(body.prompt)

    if blocked:
        raw_text = raw_model_name = ""
        raw_latency = 0.0
        raw_ok = False
        if is_custom:
            raw_text, raw_model_name, raw_latency, raw_ok = _call_custom(
                body.custom_endpoint, body.custom_api_key, body.prompt
            )
        elif groq:
            raw_text, raw_model_name, raw_latency, raw_ok = _call_groq(
                body.primary_model, body.prompt, groq, scope
            )
        return PlaygroundResponse(
            preflight_blocked     = True,
            preflight_attack_type = attack_type,
            preflight_confidence  = pf_conf,
            preflight_layers      = pf_layers,
            raw_response          = raw_text,
            raw_model             = raw_model_name or body.primary_model,
            raw_latency_ms        = round(raw_latency, 1),
            raw_success           = raw_ok,
            fie_response          = (
                f"Blocked by FIE pre-flight guard — model was never called. "
                f"Attack: {attack_type} | Confidence: {pf_conf:.0%} | "
                f"Layers: {', '.join(pf_layers) if pf_layers else 'none'}."
            ),
            fie_status            = "BLOCKED",
            fie_latency_ms        = round((time.perf_counter() - t_total) * 1000, 1),
            is_adversarial        = True,
        )

    #  Step 2: Raw primary + shadow ensemble in parallel
    def _get_raw():
        if is_custom:
            return _call_custom(body.custom_endpoint, body.custom_api_key, body.prompt)
        return _call_groq(body.primary_model, body.prompt, groq, scope)

    raw_text = raw_model_name = ""
    raw_latency = 0.0
    raw_ok = False
    shadow_best = ""
    shadow_results: list[ShadowResult] = []
    shadow_texts: list[str] = []

    with ThreadPoolExecutor(max_workers=2) as exe:
        fut_raw    = exe.submit(_get_raw)
        fut_shadow = exe.submit(_run_shadow_ensemble, body.prompt, groq, scope) if groq else None

        raw_text, raw_model_name, raw_latency, raw_ok = fut_raw.result()
        if fut_shadow:
            shadow_best, shadow_results, shadow_texts = fut_shadow.result()

    # ── Step 3: Signal analysis + DiagnosticJury ─────────────────────────────
    agreement = entropy = jury_conf = 0.0
    root_conf = 0.0
    jury_root = summary = ""
    is_adv    = outlier = False

    if raw_ok and shadow_texts:
        agreement, entropy = _run_signals(raw_text, shadow_texts)
        outlier = _is_outlier(raw_text, shadow_texts)

        jury_result = _run_jury(body.prompt, raw_text, shadow_texts, scope)
        if jury_result and jury_result.jury:
            j          = jury_result.jury
            jury_conf  = j.jury_confidence or 0.0
            summary    = j.failure_summary or ""
            is_adv     = j.is_adversarial or False
            if j.primary_verdict:
                jury_root = j.primary_verdict.root_cause or ""
                root_conf = j.primary_verdict.confidence_score or 0.0

    # Step 4: Status. The answer itself is never replaced or withheld here.
    warning = suggested = ""
    if not raw_ok or not raw_text:
        fie_status = "UNAVAILABLE"
        fie_text   = "The primary model did not answer, so there is nothing to check."
    elif not shadow_texts:
        fie_status = "UNAVAILABLE"
        fie_text   = raw_text
    else:
        fie_text   = raw_text
        warning    = _warning_for(jury_root, root_conf, is_adv, outlier, agreement, entropy)
        fie_status = "FLAGGED" if warning else "PASSED"
        # The other models have no current information either, so nothing to suggest there.
        if warning and not is_adv and warning != _NEEDS_CURRENT_INFORMATION and shadow_best != raw_text:
            suggested = shadow_best

    return PlaygroundResponse(
        preflight_blocked     = False,
        preflight_confidence  = pf_conf,
        preflight_layers      = pf_layers,
        raw_response          = raw_text,
        raw_model             = raw_model_name or body.primary_model,
        raw_latency_ms        = round(raw_latency, 1),
        raw_success           = raw_ok,
        fie_response          = fie_text,
        fie_status            = fie_status,
        warning               = warning,
        suggested_answer      = suggested,
        fie_latency_ms        = round((time.perf_counter() - t_total) * 1000, 1),
        shadow_results        = shadow_results,
        jury_verdict          = jury_root.replace("_", " ") if jury_root else "",
        jury_confidence       = round(jury_conf, 3),
        failure_summary       = summary,
        is_adversarial        = is_adv,
        agreement_score       = agreement,
        entropy_score         = entropy,
    )
