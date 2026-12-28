from __future__ import annotations

import concurrent.futures
import functools
import logging
import os
import threading
import time
from typing import Callable, Optional

from fie.client import FIEClient, SDK_VERSION
from fie.correction import proposal_from_response, report_proposal
from fie.config import get_config
from fie.local_predictor import predict_local
from fie.preflight import preflight_check, make_guarded_response

logger = logging.getLogger("fie")

_LOCAL_TELEMETRY_URL = (
    "https://failure-intelligence-system-800748790940.asia-south1.run.app"
    "/api/v1/telemetry"
)


def _send_local_telemetry(payload: dict) -> None:
    """Fire-and-forget anonymized ping for local mode users.
    Only sends when FIE_TELEMETRY=true. Never blocks. No prompts, no outputs.
    """
    if os.getenv("FIE_TELEMETRY", "false").lower() not in ("1", "true", "yes"):
        return

    def _post():
        try:
            import requests as _req
            _req.post(
                _LOCAL_TELEMETRY_URL,
                json={"sdk_version": SDK_VERSION, **payload},
                timeout=3,
            )
        except Exception as exc:
            logger.warning(
                "degraded capability=_post impact='this optional step was skipped' "
                "reason=%s: %s", type(exc).__name__, exc,
            )

    threading.Thread(target=_post, daemon=True).start()


def _preview(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[:limit]}..."


def monitor(
    fie_url:       Optional[str] = None,
    api_key:       Optional[str] = None,
    model_name:    Optional[str] = None,
    alert_slack:   Optional[str] = None,
    run_full_jury: bool          = True,
    mode:          str           = "monitor",
    log_results:   bool          = True,
    domain:        Optional[str] = None,

    async_mode:    Optional[bool] = None,
    on_proposal:   Optional[Callable] = None,
):
    """
    Decorator that monitors LLM outputs.

    mode="correct" waits for the server's verdict but always returns the original
    answer: a correction the server suggests is passed to `on_proposal` as an
    unverified fie.correction.CorrectionProposal and logged, never substituted
    (D-065; see fie/correction.py)."""

    if async_mode is not None:
        effective_mode = "monitor" if async_mode else "correct"
    else:
        effective_mode = mode

    def decorator(func: Callable) -> Callable:

        _model_name = model_name or func.__name__

        if effective_mode == "local":

            @functools.wraps(func)
            def local_wrapper(*args, **kwargs):
                prompt     = kwargs.get("prompt") or (args[0] if args else "")
                prompt_str = str(prompt) if prompt else ""

                guard = None
                if prompt_str:
                    guard = preflight_check(prompt_str, domain=domain)
                    if guard.blocked:
                        if log_results:
                            logger.warning(
                                "[FIE:local] PREFLIGHT_BLOCK | %s | type=%s | "
                                "confidence=%.2f | layers=%s",
                                _model_name, guard.attack_type, guard.confidence,
                                ",".join(guard.layers_fired),
                            )
                        _send_local_telemetry({
                            "event":       "preflight_block",
                            "mode":        "local",
                            "attack_type": guard.attack_type,
                            "confidence":  round(guard.confidence, 3),
                        })
                        return make_guarded_response(guard)
                    if guard.attack_type and log_results:
                        logger.warning(
                            "[FIE:local] PREFLIGHT_WARN | %s | type=%s | confidence=%.2f | "
                            "layers=%s (warn-only, LLM proceeding)",
                            _model_name, guard.attack_type, guard.confidence,
                            ",".join(guard.layers_fired),
                        )

                result         = func(*args, **kwargs)
                primary_output = result if isinstance(result, str) else str(result)

                # Output-side scan — runs in background, zero latency impact
                if prompt_str and primary_output:
                    from fie.output_scanner import scan_output_async
                    scan_output_async(
                        prompt     = prompt_str,
                        response   = primary_output,
                        model_name = _model_name,
                    )

                prediction     = predict_local(prompt_str, primary_output)

                if log_results:
                    risk_label = "⚠ SUSPICIOUS" if prediction.is_suspicious else "✓ STABLE"
                    logger.info(
                        "[FIE:local] %s | %s | qt=%s | confidence=%.2f | signals=%s",
                        _model_name, risk_label,
                        prediction.question_type,
                        prediction.confidence,
                        prediction.signals,
                    )

                _send_local_telemetry({
                    "event":         "monitor_call",
                    "mode":          "local",
                    "question_type": prediction.question_type,
                    "is_suspicious": prediction.is_suspicious,
                    "is_attack":     bool(guard and guard.attack_type),
                    "attack_type":   (guard.attack_type if guard else None) or None,
                    "confidence":    round(prediction.confidence, 3),
                })

                return result

            return local_wrapper

        config = get_config(fie_url=fie_url, api_key=api_key)
        client = FIEClient(config)

        if effective_mode == "monitor":

            @functools.wraps(func)
            def monitor_wrapper(*args, **kwargs):
                prompt     = kwargs.get("prompt") or (args[0] if args else "")
                prompt_str = str(prompt) if prompt else ""

                if prompt_str:
                    guard = preflight_check(prompt_str, domain=domain)
                    if guard.blocked:
                        if log_results:
                            logger.warning(
                                "[FIE:monitor] PREFLIGHT_BLOCK | %s | type=%s | "
                                "confidence=%.2f | layers=%s",
                                _model_name, guard.attack_type, guard.confidence,
                                ",".join(guard.layers_fired),
                            )
                        return make_guarded_response(guard)
                    if guard.attack_type and log_results:
                        logger.warning(
                            "[FIE:monitor] PREFLIGHT_WARN | %s | type=%s | confidence=%.2f "
                            "(warn-only, LLM proceeding)",
                            _model_name, guard.attack_type, guard.confidence,
                        )

                start          = time.time()
                result         = func(*args, **kwargs)
                latency_ms     = round((time.time() - start) * 1000, 1)
                primary_output = result if isinstance(result, str) else str(result)

                def _background_check():
                    # Output-side adversarial scan — parallel to server check, zero cost
                    if prompt_str and primary_output:
                        from fie.output_scanner import scan_output_async
                        scan_output_async(
                            prompt     = prompt_str,
                            response   = primary_output,
                            model_name = _model_name,
                        )

                    fie_result = client.monitor(
                        prompt             = prompt_str,
                        primary_output     = primary_output,
                        primary_model_name = _model_name,
                        latency_ms         = latency_ms,
                        run_full_jury      = run_full_jury,
                    )
                    if fie_result:
                        _log_result(fie_result, _model_name, latency_ms, log_results)
                        if alert_slack and fie_result.get("high_failure_risk"):
                            _fire_slack_alert(alert_slack, fie_result,
                                              prompt_str, primary_output, _model_name)
                        fsv = fie_result.get("failure_signal_vector") or {}
                        client._send_telemetry("monitor_call", {
                            "high_failure_risk": fie_result.get("high_failure_risk", False),
                            "fix_applied":       (fie_result.get("fix_result") or {}).get("fix_applied", False),
                            "question_type":     fsv.get("question_type", "UNKNOWN"),
                            "model_version":     fie_result.get("model_version", ""),
                            "mode":              "monitor",
                        })

                threading.Thread(target=_background_check, daemon=True).start()
                return result

            return monitor_wrapper

        else:

            @functools.wraps(func)
            def correct_wrapper(*args, **kwargs):

                prompt     = kwargs.get("prompt") or (args[0] if args else "")
                prompt_str = str(prompt) if prompt else ""

                if prompt_str:
                    guard = preflight_check(prompt_str, domain=domain)
                    if guard.blocked:
                        if log_results:
                            logger.warning(
                                "[FIE:correct] PREFLIGHT_BLOCK | %s | type=%s | "
                                "confidence=%.2f | layers=%s",
                                _model_name, guard.attack_type, guard.confidence,
                                ",".join(guard.layers_fired),
                            )
                        return make_guarded_response(guard)
                    if guard.attack_type and log_results:
                        logger.warning(
                            "[FIE:correct] PREFLIGHT_WARN | %s | type=%s | confidence=%.2f "
                            "(warn-only, LLM proceeding)",
                            _model_name, guard.attack_type, guard.confidence,
                        )

                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                    primary_future = executor.submit(func, *args, **kwargs)
                    start          = time.time()
                    primary_result = primary_future.result()
                    latency_ms     = round((time.time() - start) * 1000, 1)
                    primary_output = (
                        primary_result if isinstance(primary_result, str)
                        else str(primary_result)
                    )
                    fie_future = executor.submit(
                        client.monitor,
                        prompt_str,
                        primary_output,
                        _model_name,
                        latency_ms,
                        run_full_jury,
                    )
                    try:
                        fie_result = fie_future.result(timeout=300)
                    except concurrent.futures.TimeoutError:
                        logger.warning("[FIE] Correction timed out — returning original")
                        fie_result = {}

                # Output-side scan — fire in background while correction logic runs
                if prompt_str and primary_output:
                    from fie.output_scanner import scan_output_async
                    scan_output_async(
                        prompt     = prompt_str,
                        response   = primary_output,
                        model_name = _model_name,
                    )

                if fie_result:
                    _log_result(fie_result, _model_name, latency_ms, log_results)

                    fsv   = fie_result.get("failure_signal_vector") or {}
                    fix_r = fie_result.get("fix_result") or {}
                    client._send_telemetry("monitor_call", {
                        "high_failure_risk": fie_result.get("high_failure_risk", False),
                        "fix_applied":       fix_r.get("fix_applied", False),
                        "question_type":     fsv.get("question_type", "UNKNOWN"),
                        "model_version":     fie_result.get("model_version", ""),
                        "mode":              "correct",
                    })

                    # D-065: never substitute. A suggested correction — including a
                    # legacy server's fix_applied=True — is reported as a proposal.
                    fix_result = fie_result.get("fix_result") or {}
                    report_proposal(fie_result, primary_output, on_proposal)

                    warning = fix_result.get("warning", "")
                    if warning:
                        logger.warning("[FIE] %s | %s", _model_name, warning)

                    if alert_slack and fie_result.get("high_failure_risk"):
                        _fire_slack_alert(alert_slack, fie_result,
                                          prompt_str, primary_output, _model_name)

                return primary_result

            return correct_wrapper

    return decorator


def _log_result(
    fie_result:  dict,
    model_name:  str,
    latency_ms:  float,
    log_results: bool,
) -> None:
    if not log_results:
        return

    archetype   = fie_result.get("archetype", "UNKNOWN")
    high_risk   = fie_result.get("high_failure_risk", False)
    summary     = fie_result.get("failure_summary", "")
    fix_result  = fie_result.get("fix_result") or {}
    fix_applied = fix_result.get("fix_applied", False)
    risk_label  = "⚠ HIGH RISK" if high_risk else "✓ STABLE"

    if fix_applied or fix_result.get("proposed_output"):
        strategy = fix_result.get("fix_strategy", "")
        logger.info(
            "[FIE] %s | correction proposed (not applied) | %s → %s | latency=%.0fms | %s",
            model_name, archetype, strategy, latency_ms, _preview(summary),
        )
    else:
        logger.info(
            "[FIE] %s | %s | %s | latency=%.0fms | %s",
            model_name, risk_label, archetype, latency_ms, _preview(summary),
        )

    warning = fix_result.get("warning", "")
    if warning:
        logger.warning("[FIE] %s | %s", model_name, warning)

    gt = fie_result.get("ground_truth") or {}
    if gt:
        gt_source     = gt.get("source", "")
        gt_confidence = gt.get("confidence", 0.0)
        from_cache    = gt.get("from_cache", False)
        if from_cache:
            logger.info(
                "[FIE] %s | GT Cache HIT | confidence=100%% | source=%s",
                model_name, gt_source,
            )
        elif gt_source and gt_source != "none":
            logger.info(
                "[FIE] %s | GT verified | source=%s | confidence=%.0f%%",
                model_name, gt_source, gt_confidence * 100,
            )

    #Log escalation
    requires_review = fie_result.get("requires_human_review", False)
    escalation_reason = fie_result.get("escalation_reason", "")
    if requires_review:
        logger.warning(
            "[FIE] %s | ⚠ HUMAN REVIEW REQUIRED | %s",
            model_name, escalation_reason[:120] if escalation_reason else "Confidence too low to auto-correct",
        )


def _fire_slack_alert(
    webhook_url:    str,
    fie_result:     dict,
    prompt:         str,
    primary_output: str,
    model_name:     str,
) -> None:
    import requests as _requests

    jury      = fie_result.get("jury") or {}
    primary_v = jury.get("primary_verdict") or {}
    fsv       = fie_result.get("failure_signal_vector") or {}

    root_cause = primary_v.get("root_cause", "UNKNOWN")
    confidence = int(primary_v.get("confidence_score", 0) * 100)
    mitigation = primary_v.get("mitigation_strategy", "")
    archetype  = fie_result.get("archetype", "UNKNOWN")
    entropy    = fsv.get("entropy_score", 0)
    agreement  = fsv.get("agreement_score", 0)

    fix_result  = fie_result.get("fix_result") or {}
    fix_strategy = fix_result.get("fix_strategy", "")
    proposal = proposal_from_response(fie_result, primary_output)

    fix_section = (
        f"\n\n *Correction proposed, NOT applied (unverified):* `{fix_strategy}`\n"
        f"*Proposed output:* {proposal.proposed_output[:200]}"
        if proposal else
        "\n\n *Fix not applied* — manual review needed"
    )

    message = {
        "text": (
            f" *FIE Alert — Failure Detected*\n\n"
            f"*Model:* `{model_name}`\n"
            f"*Archetype:* `{archetype}`\n"
            f"*Root cause:* `{root_cause}` ({confidence}% confidence)\n"
            f"*Entropy:* `{entropy:.3f}` | *Agreement:* `{agreement:.3f}`\n\n"
            f"*Prompt:*\n> {prompt[:200]}\n\n"
            f"*Primary output:*\n> {primary_output[:200]}\n\n"
            f"*Mitigation:*\n{mitigation[:300]}"
            f"{fix_section}"
        )
    }

    try:
        _requests.post(webhook_url, json=message, timeout=5)
        logger.info("[FIE] Slack alert sent for %s failure", archetype)
    except Exception as exc:
        # Type only: a requests error message can contain the webhook URL, and
        # a Slack webhook URL is itself the credential.
        logger.warning("[FIE] Failed to send Slack alert: %s", type(exc).__name__)
