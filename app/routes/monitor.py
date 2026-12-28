from __future__ import annotations
import logging
import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Request
from app.limiter import rate_limit
from app.routes._helpers import build_failure_signal
from engine.agents.failure_agent import failure_agent
from app.schemas import (
    MonitorRequest,
    MonitorResponse,
    OllamaModelResult,
    FeedbackRequest,
    FeedbackResponse,
)
from app.auth_guard import (
    Principal,
    ensure_principal,
    is_current_admin,
    require_platform_admin,
    require_tenant,
)
from app.security_events import emit
from app.tenancy import TenantScope, tenant_analytics
from engine.reliability_contract import (
    WARN_ONLY,
    assess_ground_truth,
    contain_fix,
    decide_action,
    ensemble_available,
    provenance_label as contract_provenance_label,
)
from storage.tenant_store import (
    TenantStore,
    calibration_stats_all_tenants,
    recent_signal_logs_all_tenants,
)
from config import get_settings
logger   = logging.getLogger(__name__)
settings = get_settings()
router   = APIRouter()

# Returned when the input guard could not scan the prompt (D-078).
_GUARD_UNAVAILABLE = "The input guard is unavailable, so the request was not processed. Retry later."


#POST /monitor
@router.post("/monitor", response_model=MonitorResponse)
@rate_limit("60/minute")
def monitor(
    request:   Request,
    body:      MonitorRequest,
    principal: Principal = Depends(require_tenant),
) -> MonitorResponse:

    from app.schemas import DiagnosticRequest, InferenceRequest, MathematicalMetrics
    from engine.explainability.explanation_builder import attach_explanations_to_monitor
    from engine.detector.embedding import compute_embedding_distance
    from engine.archetypes.labeling import assign_failure_label

    # Everything this request reads or writes is bounded by the caller's tenant.
    # The scope is passed explicitly to every helper, including the ones that run
    # in thread pools; nothing below takes a tenant from the request body.
    principal = ensure_principal(principal)
    scope     = TenantScope(principal)
    store     = TenantStore(scope)
    analytics = tenant_analytics.for_scope(scope)

    # Step 0: Usage enforcement, BEFORE the scan (WP-023). A scan is work done for
    # the tenant, so it is paid for first; a tenant over its limit gets no scans.
    # increment_usage() checks and spends atomically, so N remaining calls admit
    # exactly N concurrent requests.
    try:
        from app.auth import increment_usage
        allowed = increment_usage(principal.tenant_id)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=(
                    "Usage limit reached for your plan. "
                    "Upgrade your plan or contact support."
                ),
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Failed to update usage counters: %s", type(exc).__name__)

    # Pre-flight guard. It fails CLOSED (D-078): if the guard raises, or reports
    # that the prompt was not scanned and still lets it through, the request is
    # refused with 503. An unscanned prompt must never reach the pipeline as if
    # it had been checked.
    if body.prompt:
        try:
            from fie.preflight import preflight_check
            _guard = preflight_check(body.prompt)
        except Exception as _pf_exc:
            logger.error("SERVER_PREFLIGHT_UNAVAILABLE | reason=%s | request refused (fail closed)",
                         type(_pf_exc).__name__)
            raise HTTPException(status_code=503, detail=_GUARD_UNAVAILABLE)
        if getattr(_guard, "scan_failed", False) and not _guard.blocked:
            logger.error("SERVER_PREFLIGHT_UNAVAILABLE | reason=scan_failed | request refused (fail closed)")
            raise HTTPException(status_code=503, detail=_GUARD_UNAVAILABLE)
        if _guard.blocked:
            logger.warning(
                "SERVER_PREFLIGHT_BLOCK | attack_type=%s confidence=%.3f layers=%s",
                _guard.attack_type, _guard.confidence,
                ",".join(_guard.layers_fired),
            )
            # Persist so the dashboard can count and display blocked attacks
            try:
                _blocked_record = InferenceRequest(
                    request_id      = str(uuid.uuid4())[:12],
                    tenant_id       = principal.tenant_id,
                    timestamp       = datetime.utcnow(),
                    model_name      = body.primary_model_name or "blocked",
                    model_version   = "preflight-v1",
                    temperature     = 0.0,
                    latency_ms      = 0.0,
                    input_text      = body.prompt or "",
                    output_text     = "",
                    is_adversarial  = True,
                    guard_attack_type = _guard.attack_type,
                    guard_confidence  = _guard.confidence,
                    archetype         = "ADVERSARIAL_PROMPT",
                    metrics         = MathematicalMetrics(
                        entropy         = 1.0,
                        agreement_score = 0.0,
                    ),
                )
                store.save_inference(_blocked_record)
            except Exception as _save_exc:
                logger.debug("Failed to persist blocked attack record: %s", _save_exc)

            from app.schemas import FailureSignalVector
            return MonitorResponse(
                shadow_model_results   = [],
                all_model_outputs      = [body.primary_output],
                ollama_available       = False,
                failure_signal_vector  = FailureSignalVector(
                    agreement_score       = 1.0,
                    fsd_score             = 0.0,
                    answer_counts         = {},
                    entropy_score         = 0.0,
                    ensemble_disagreement = False,
                    ensemble_similarity   = 1.0,
                    high_failure_risk     = True,
                ),
                archetype              = "ADVERSARIAL_PROMPT",
                embedding_distance     = 0.0,
                high_failure_risk      = True,
                failure_summary        = (
                    f"Prompt blocked by pre-flight guard: {_guard.attack_type} "
                    f"(confidence={_guard.confidence:.0%}). "
                    "Primary LLM was not invoked."
                ),
                requires_human_review  = False,
                escalation_reason      = "",
                guard_blocked          = True,
                guard_attack_type      = _guard.attack_type,
                guard_confidence       = _guard.confidence,
            )

    # Step 1: Session context threading
    if body.session_id and not body.context:
        try:
            from engine.session_store import get_context
            _auto_ctx = get_context(body.session_id, tenant_id=principal.tenant_id)
            if _auto_ctx:
                body = body.model_copy(update={"context": _auto_ctx})
                logger.info(
                    "SessionStore: auto-injected %d turns for session %s",
                    len(_auto_ctx), body.session_id,
                )
        except Exception as _sess_exc:
            logger.debug("SessionStore fetch failed (non-fatal): %s", _sess_exc)

    # Step 2: Shadow model fan-out
    ollama_available   = False
    shadow_results_raw = []

    from engine.canary_tracker import generate_canary, build_canary_system_prompt
    _canary_token     = generate_canary()
    _canary_sysprompt = build_canary_system_prompt(_canary_token)

    if settings.groq_enabled and settings.groq_api_key:
        from engine.groq_service import get_groq_service
        groq = get_groq_service()
        if groq:
            groq_results       = groq.fan_out_with_confidence(
                body.prompt, system_message=_canary_sysprompt, cache_scope=scope,
            )
            shadow_results_raw = groq_results
            successful         = [r for r in groq_results if r.success]
            ollama_available   = len(successful) > 0
            logger.info(
                "Groq shadow models: %d/%d responded | confidences=%s",
                len(successful), len(groq_results),
                [r.model_confidence for r in successful],
            )
        else:
            logger.warning("Groq service unavailable — running without shadow models")
    else:
        logger.warning(
            "No shadow model provider configured. Add GROQ_API_KEY=gsk_xxx to .env"
        )

    # Step 3: Build model_outputs list
    model_outputs: list[str] = [body.primary_output]
    shadow_weights: list[float] = []
    for r in shadow_results_raw:
        if r.success and r.output_text:
            model_outputs.append(r.output_text)
            shadow_weights.append(getattr(r, "confidence_weight", 2.0))

    shadow_model_results = [
        OllamaModelResult(
            model_name = r.model_name,
            output_text= r.output_text,
            latency_ms = r.latency_ms,
            success    = r.success,
            error      = r.error,
        )
        for r in shadow_results_raw
    ]

    # Step 4: Signal analysis
    signal    = build_failure_signal(model_outputs)
    primary   = model_outputs[0]
    secondary = model_outputs[1] if len(model_outputs) > 1 else model_outputs[0]
    embedding = compute_embedding_distance(primary, secondary)

    from engine.question_classifier import classify as _classify_question, pipeline_gates
    _question_type  = _classify_question(body.prompt)
    _pipeline_gates = pipeline_gates(_question_type)
    signal = signal.model_copy(update={"question_type": _question_type})

    _has_context = bool(body.context)
    archetype = assign_failure_label({
        "entropy_score":             signal.entropy_score,
        "agreement_score":           signal.agreement_score,
        "ensemble_disagreement":     signal.ensemble_disagreement,
        "high_failure_risk":         signal.high_failure_risk,
        "latency_ms":                0.0,
        "question_type":             _question_type,
        "is_constitutional_refusal": body.is_constitutional_refusal,
        "has_conversation_context":  _has_context,
    })

    # This tenant's own clusters and trend. One tenant's traffic never moves another's.
    analytics.assign(signal)
    analytics.record(signal)

    # Spike alert — EMA high-risk rate >= 40%
    try:
        from app.notifications import notify_degradation_spike
        _trend_snap = analytics.trend_summary()
        _risk_rate  = _trend_snap.get("ema_high_risk_rate", 0.0)
        if _risk_rate >= 0.40:
            notify_degradation_spike(
                tenant_id   = principal.tenant_id,
                risk_pct    = _risk_rate * 100,
                ema_entropy = _trend_snap.get("ema_entropy", 0.0),
                velocity    = _trend_snap.get("degradation_velocity", 0.0),
                total       = _trend_snap.get("signals_recorded", 0),
                to          = principal.subject,
            )
    except Exception as _spike_exc:
        logger.debug("Spike notification failed (non-fatal): %s", _spike_exc)

    # Step 4b: Reasoning verification
    reasoning_verification_schema = None
    if _question_type == "REASONING":
        try:
            from engine.reasoning.reasoning_verifier import verify_reasoning
            from app.schemas import ReasoningVerification, ReasoningStepResult
            _shadow_texts = [r.output_text for r in shadow_results_raw if r.success and r.output_text]
            _rr = verify_reasoning(
                question       = body.prompt,
                primary_answer = body.primary_output,
                shadow_outputs = _shadow_texts,
                shadow_weights = shadow_weights[:len(_shadow_texts)],
                use_groq       = True,
            )
            # Upgrade high_failure_risk if reasoning failure detected with high confidence
            if _rr.failure_detected and _rr.confidence >= 0.55:
                signal = signal.model_copy(update={"high_failure_risk": True})
            # Convert engine dataclass → Pydantic schema
            reasoning_verification_schema = ReasoningVerification(
                failure_detected = _rr.failure_detected,
                failure_type     = _rr.failure_type,
                confidence       = _rr.confidence,
                total_steps      = _rr.total_steps,
                first_failed_step= _rr.first_failed_step,
                steps            = [
                    ReasoningStepResult(
                        index        = s.index,
                        text         = s.text,
                        step_type    = s.step_type,
                        is_correct   = s.is_correct,
                        confidence   = s.confidence,
                        failure_note = s.failure_note,
                        verification_status = getattr(s, "verification_status", "NOT_CHECKED"),
                    )
                    for s in _rr.steps
                ],
                pipeline_trace              = _rr.pipeline_trace,
                socratic_probes_run         = _rr.socratic.probes_run         if _rr.socratic else 0,
                socratic_contradiction_found= _rr.socratic.contradiction_found if _rr.socratic else False,
                socratic_score              = _rr.socratic.contradiction_score if _rr.socratic else 0.0,
            )
            logger.info(
                "reasoning_verification: failure=%s type=%s conf=%.3f steps=%d",
                _rr.failure_detected, _rr.failure_type, _rr.confidence, _rr.total_steps,
            )
        except Exception as _rv_exc:
            logger.warning("reasoning_verification failed (non-fatal): %s", _rv_exc)

    # Step 5: DiagnosticJury
    jury_verdict = None
    if body.run_full_jury:
        diag_request = DiagnosticRequest(
            prompt        = body.prompt,
            model_outputs = model_outputs,
            latency_ms    = body.latency_ms,
            canary_token  = _canary_token,
        )
        diag_response = failure_agent.run_diagnostic(
            diag_request, registry=analytics, tracker=analytics,
        )
        jury_verdict  = diag_response.jury

    # The shared attack-pattern index is platform data. A request never adds to
    # it: doing so copied one tenant's prompt into state that every other tenant's
    # results depend on.

    # Step 5b: Multi-turn escalation
    multi_turn_result = None
    if body.conversation_id:
        try:
            from engine.multi_turn_tracker import check_multi_turn_escalation
            _jury_is_adversarial = bool(jury_verdict and jury_verdict.is_adversarial)
            _jury_confidence     = jury_verdict.jury_confidence if jury_verdict else 0.0
            mt = check_multi_turn_escalation(
                conversation_id        = body.conversation_id,
                prompt                 = body.prompt,
                question_type          = _question_type,
                is_adversarial         = _jury_is_adversarial,
                adversarial_confidence = _jury_confidence,
                tenant_id              = principal.tenant_id,
            )
            if mt.is_escalating:
                multi_turn_result = {
                    "is_escalating": True,
                    "confidence":    mt.confidence,
                    "pattern":       mt.pattern,
                    "turn_count":    mt.turn_count,
                    "evidence":      mt.evidence,
                }
                logger.warning(
                    "MULTI_TURN_ESCALATION | pattern=%s conf=%.3f", mt.pattern, mt.confidence,
                )
        except Exception as exc:
            logger.warning("multi_turn_tracker failed (non-fatal): %s", exc)

    # Step 5c: Model extraction detection
    extraction_result = None
    try:
        from engine.model_extraction_tracker import check_model_extraction
        ext = check_model_extraction(
            tenant_id       = principal.tenant_id,
            prompt          = body.prompt or "",
            conversation_id = body.conversation_id,
        )
        if ext.is_extracting:
            extraction_result = {
                "is_extracting": True,
                "confidence":    ext.confidence,
                "pattern":       ext.pattern,
                "evidence":      ext.evidence,
            }
            logger.warning(
                "MODEL_EXTRACTION | pattern=%s conf=%.3f", ext.pattern, ext.confidence,
            )
    except Exception as exc:
        logger.debug("model_extraction_tracker failed (non-fatal): %s", exc)

    # Step 6: Failure summary
    if jury_verdict and jury_verdict.failure_summary:
        failure_summary = jury_verdict.failure_summary
    elif signal.high_failure_risk:
        failure_summary = (
            f"High failure risk detected — archetype: {archetype}. "
            f"Entropy: {signal.entropy_score:.3f}, "
            f"Agreement: {signal.agreement_score:.3f}"
        )
    elif not ensemble_available(sum(1 for r in shadow_model_results if r.success)):
        # Fewer than two shadow answers: disagreement cannot be measured, so the
        # absence of a risk signal is not evidence of stability (D-060).
        failure_summary = (
            f"Shadow ensemble unavailable — stability not assessed — archetype: {archetype}"
        )
    else:
        failure_summary = f"Model outputs are stable — archetype: {archetype}"

    # Step 7: Ground Truth pipeline + auto-fix
    fix_result_schema     = None
    gt_result_schema      = None
    gt_pipeline_result    = None   # raw dataclass — carries provenance_label/category
    requires_human_review = False
    escalation_reason_str = ""
    _gt_skip_reason       = "no_jury_verdict"
    _fallback_cleared_review = False   # legacy behaviour, kept only as a classifier input
    _rag_insufficient     = False

    if jury_verdict and jury_verdict.primary_verdict:
        _gt_skip_reason = ""
        try:
            from engine.fix_engine import apply_fix, prompt_requires_live_data
            from app.schemas import FixResult as FixResultSchema, GroundTruthVerification

            primary_v    = jury_verdict.primary_verdict
            root_cause   = primary_v.root_cause
            confidence   = primary_v.confidence_score
            shadow_texts = [r.output_text for r in shadow_model_results if r.success and r.output_text]

            if not signal.high_failure_risk:
                raise RuntimeError("Auto-fix skipped: primary output matches shadow consensus.")

            if confidence < 0.45:
                raise RuntimeError(
                    f"Auto-fix skipped: jury confidence {confidence:.2f} below minimum 0.45."
                )

            if not _pipeline_gates.get("run_wikidata", True) and not _pipeline_gates.get("run_serper", True):
                raise RuntimeError(
                    f"Auto-fix skipped: question_type={_question_type} does not use external GT."
                )

            from engine.verifier.ground_truth_pipeline import run_ground_truth_pipeline
            gt = run_ground_truth_pipeline(
                prompt          = body.prompt,
                primary_output  = body.primary_output,
                root_cause      = root_cause,
                jury_confidence = jury_verdict.jury_confidence,
                shadow_outputs  = shadow_texts,
                shadow_weights  = shadow_weights,
                use_wikidata    = _pipeline_gates.get("run_wikidata", True),
                use_serper      = _pipeline_gates.get("run_serper",   True),
                question_type   = _question_type,
                scope           = scope,
            )
            gt_pipeline_result = gt   # keep raw result for provenance enrichment
            gt_result_schema = GroundTruthVerification(
                verified_answer     = gt.verified_answer,
                confidence          = gt.confidence,
                source              = gt.source,
                from_cache          = gt.from_cache,
                requires_escalation = gt.requires_escalation,
                escalation_reason   = gt.escalation_reason,
                pipeline_trace      = gt.pipeline_trace,
            )
            logger.info(
                "GT pipeline done | source=%s escalate=%s confidence=%.3f",
                gt.source, gt.requires_escalation, gt.confidence,
            )

            if gt.requires_escalation:
                requires_human_review = True
                escalation_reason_str = gt.escalation_reason
                failure_summary = (
                    "HUMAN REVIEW REQUIRED: "
                    f"FIE could not establish reliable ground truth. {gt.escalation_reason[:150]}"
                )
                fix_result_schema = FixResultSchema(
                    fixed_output      = body.primary_output,
                    fix_applied       = False,
                    fix_strategy      = "HUMAN_ESCALATION",
                    fix_explanation   = gt.escalation_reason,
                    original_output   = body.primary_output,
                    root_cause        = root_cause,
                    fix_confidence    = 0.0,
                    improvement_score = 0.0,
                    warning=(
                        "FIE could not verify a reliable correction. "
                        "This inference has been queued for human review."
                    ),
                )

            elif gt.verified_answer and gt.verified_answer != body.primary_output:
                fix_result_schema = FixResultSchema(
                    fixed_output      = gt.verified_answer,
                    fix_applied       = True,
                    fix_strategy      = f"GT_VERIFIED ({gt.source})",
                    fix_explanation   = (
                        f"Ground truth pipeline verified the correct answer from {gt.source}. "
                        f"Primary output contradicted verified source. "
                        f"Confidence: {gt.confidence:.0%}."
                    ),
                    original_output   = body.primary_output,
                    root_cause        = root_cause,
                    fix_confidence    = gt.confidence,
                    improvement_score = gt.confidence,
                    warning           = "",
                )
                failure_summary = (
                    f"AUTO-FIXED: GT_VERIFIED applied via {gt.source}. "
                    f"Confidence: {gt.confidence:.0%}."
                )
                logger.info(
                    "GT pipeline applied fix | source=%s confidence=%.3f",
                    gt.source, gt.confidence,
                )

            else:
                fix = apply_fix(
                    prompt         = body.prompt,
                    primary_output = body.primary_output,
                    shadow_outputs = shadow_texts,
                    root_cause     = root_cause,
                    confidence     = confidence,
                    model_fn       = None,
                    shadow_weights = shadow_weights,
                )
                if fix is not None:
                    fix_result_schema = FixResultSchema(
                        fixed_output      = fix.fixed_output,
                        fix_applied       = fix.fix_applied,
                        fix_strategy      = fix.fix_strategy,
                        fix_explanation   = fix.fix_explanation,
                        original_output   = fix.original_output,
                        root_cause        = fix.root_cause,
                        fix_confidence    = fix.fix_confidence,
                        improvement_score = fix.improvement_score,
                        warning           = fix.warning,
                    )
                    if fix.requires_human_review:
                        requires_human_review = True
                        escalation_reason_str = fix.escalation_reason
                        failure_summary = (
                            "HUMAN REVIEW REQUIRED: "
                            f"{fix.escalation_reason[:150]}"
                        )
                    elif fix.fix_applied:
                        failure_summary = (
                            f"AUTO-FIXED: {fix.fix_strategy} applied. "
                            f"{fix.fix_explanation[:150]}"
                        )
                        logger.info(
                            "Auto-fix applied | strategy=%s confidence=%.3f",
                            fix.fix_strategy, fix.fix_confidence,
                        )

            # ── Wikipedia RAG fallback ───────────────────────────────────────
            # BEHAVIOUR CHANGE (deliberate). This block used to be indented one
            # level deeper, inside the `else:` arm above, so it could only run
            # when the ground-truth pipeline neither escalated nor produced a
            # verified answer. That made it unreachable from the escalation
            # path — even though its own fix_explanation ("Shadow-model
            # consensus unavailable...") describes precisely that case, and its
            # guard tests `not fix_result_schema.fix_applied`, which is the flag
            # the escalation branch sets. The fallback was written as a safety
            # net for escalation and was silently excluded from it.
            #
            # Dedented to the level of the if/elif/else so it now runs whenever
            # no fix has been applied yet, regardless of which arm ran. Net
            # effect: some inferences that previously returned HUMAN_ESCALATION
            # now return a Wikipedia-grounded correction. That is a real change
            # in output, not a refactor — revert this hunk to restore the old
            # (escalate-only) behaviour.
            if (
                (fix_result_schema is None or not fix_result_schema.fix_applied)
                and root_cause in {"KNOWLEDGE_BOUNDARY_FAILURE", "FACTUAL_HALLUCINATION"}
                and not prompt_requires_live_data(body.prompt)
            ):
                from engine.rag_grounder import ground_with_wikipedia
                rag = ground_with_wikipedia(body.prompt, body.primary_output)
                if rag.success:
                    fix_result_schema = FixResultSchema(
                        fixed_output      = rag.grounded_answer,
                        fix_applied       = True,
                        fix_strategy      = "RAG_GROQ_GROUNDING",
                        fix_explanation   = (
                            "Shadow-model consensus unavailable. FIE used "
                            "Wikipedia-grounded retrieval and Groq-based correction."
                        ),
                        original_output   = body.primary_output,
                        root_cause        = root_cause,
                        fix_confidence    = rag.confidence,
                        improvement_score = rag.confidence,
                        warning           = f"Grounded source: {rag.source}",
                    )
                    failure_summary = "AUTO-FIXED: RAG_GROQ_GROUNDING applied via Wikipedia."
                    _rag_insufficient = rag.insufficient_context
                    # D-060 (OD-R2): a generated fallback answer never clears a
                    # human-review escalation. The legacy code cleared it here; that
                    # value is still what the classifier sees (Step 8), nothing else.
                    _fallback_cleared_review = requires_human_review

        except Exception as exc:
            if "Auto-fix skipped" in str(exc):
                _gt_skip_reason = str(exc)
                logger.debug(str(exc))
            else:
                logger.error("Fix engine failed: %s", exc, exc_info=True)

    # Step 8: XGBoost classifier
    _xgb_prob   = None
    _config_ver = "default"
    try:
        from engine.failure_classifier import predict as _clf_predict
        from engine.fie_config import get_threshold, get_config_version

        _jury_conf_xgb    = jury_verdict.jury_confidence if jury_verdict else 0.0
        _jury_verd_str    = (
            jury_verdict.primary_verdict.root_cause
            if jury_verdict and jury_verdict.primary_verdict else "NONE"
        )
        _gt_source_xgb    = gt_result_schema.source          if gt_result_schema  else "none"
        _gt_conf_xgb      = gt_result_schema.confidence      if gt_result_schema  else 0.0
        _fix_applied_xgb  = fix_result_schema.fix_applied    if fix_result_schema else False
        _fix_strategy_xgb = fix_result_schema.fix_strategy   if fix_result_schema else ""
        _fix_conf_xgb     = fix_result_schema.fix_confidence if fix_result_schema else 0.0
        _gt_override_xgb  = (
            fix_result_schema is not None
            and fix_result_schema.fix_applied
            and gt_result_schema is not None
            and gt_result_schema.source not in ("none", "shadow_consensus")
        )

        # Provenance at this point — GT pipeline result takes priority,
        from engine.question_classifier import classify_provenance_category as _cprov
        _prov_cat_xgb = (
            gt_pipeline_result.provenance_category
            if gt_pipeline_result is not None
            else _cprov(_question_type, body.prompt)
        )
        _prov_lbl_xgb = (
            gt_pipeline_result.provenance_label
            if gt_pipeline_result is not None
            else "UNVERIFIED_MODEL_INFERENCE"
        )

        _xgb_is_failure, _xgb_prob = _clf_predict(
            agreement_score     = signal.agreement_score,
            entropy_score       = signal.entropy_score,
            jury_confidence     = _jury_conf_xgb,
            fix_confidence      = _fix_conf_xgb,
            gt_confidence       = _gt_conf_xgb,
            high_failure_risk   = signal.high_failure_risk,
            fix_applied         = _fix_applied_xgb,
            requires_escalation = requires_human_review and not _fallback_cleared_review,
            gt_override         = _gt_override_xgb,
            archetype           = archetype,
            jury_verdict_str    = _jury_verd_str,
            fix_strategy        = _fix_strategy_xgb,
            gt_source           = _gt_source_xgb,
            question_type       = _question_type,
            provenance_category    = _prov_cat_xgb,
            provenance_label       = _prov_lbl_xgb,
            reasoning_failure_type = (
                reasoning_verification_schema.failure_type
                if reasoning_verification_schema else "NOT_APPLICABLE"
            ),
            reasoning_confidence   = (
                reasoning_verification_schema.confidence
                if reasoning_verification_schema else 0.0
            ),
        )

        _xgb_threshold  = get_threshold(_question_type)
        _xgb_is_failure = _xgb_prob >= _xgb_threshold
        _config_ver     = get_config_version()
        signal = signal.model_copy(update={"high_failure_risk": _xgb_is_failure})
        logger.info(
            "XGBoost post-GT: prob=%.4f threshold=%.3f is_failure=%s qt=%s gt_source=%s",
            _xgb_prob, _xgb_threshold, _xgb_is_failure, _question_type, _gt_source_xgb,
        )
    except Exception as _clf_exc:
        logger.warning("XGBoost classifier unavailable, keeping POET decision: %s", _clf_exc)

    # Step 8b: Reliability contract (D-060). Everything above is the engine's
    # unchanged proposal — the classifier and the signal log (Step 9b) read it.
    # Everything below delivers the contract's decision: the original answer is
    # kept, a proposed correction is reported but not applied, an escalation
    # stays escalated, and labels claim no more than the evidence shows.
    _proposed_fix_schema = fix_result_schema
    _shadow_successes    = sum(1 for r in shadow_model_results if r.success)
    _time_sensitive      = (
        _question_type == "TEMPORAL"
        or bool(jury_verdict and jury_verdict.primary_verdict
                and jury_verdict.primary_verdict.root_cause == "TEMPORAL_KNOWLEDGE_CUTOFF")
        or getattr(gt_pipeline_result, "provenance_category", "") in
           ("LIVE_WORLD_STATE", "USER_SPECIFIC_STATE", "MIXED_SYNTHESIS")
    )
    _assessment          = assess_ground_truth(gt_pipeline_result, body.primary_output, _time_sensitive)
    if gt_pipeline_result is None and _gt_skip_reason:
        _assessment.reasons.append(_gt_skip_reason)
    if not ensemble_available(_shadow_successes):
        _assessment.reasons.append(f"ensemble_unavailable ({_shadow_successes} shadow responses)")
    if _rag_insufficient:
        _assessment.reasons.append("wikipedia_context_insufficient")

    fix_result_schema, _proposed_output, _proposed_strategy = contain_fix(
        _proposed_fix_schema, body.primary_output,
    )
    if _proposed_output and failure_summary.startswith("AUTO-FIXED: "):
        failure_summary = (
            "CORRECTION PROPOSED, NOT APPLIED (warn-only): "
            + failure_summary[len("AUTO-FIXED: "):]
        )
    if _fallback_cleared_review and not failure_summary.startswith("HUMAN REVIEW REQUIRED"):
        failure_summary = f"HUMAN REVIEW REQUIRED: {escalation_reason_str[:150]} | {failure_summary}"

    _action = decide_action(
        _assessment.state, _assessment.verifier,
        requires_human_review, signal.high_failure_risk,
    )
    _proposal_source = ""
    if _proposed_output:
        _proposal_source = (
            f"cache:{gt_pipeline_result.cache_source_class or 'unknown'}"
            if _assessment.verifier == "cache" else _proposed_strategy
        )
    from app.schemas import ReliabilityAssessment
    reliability_schema = ReliabilityAssessment(
        proposal_source    = _proposal_source,
        proposal_status    = "UNVERIFIED_PROPOSAL" if _proposed_output else "",
        evidence_state     = _assessment.state.value,
        answer_action      = _action.value,
        verifier           = _assessment.verifier,
        reasons            = _assessment.reasons,
        evidence_source    = _assessment.evidence_source,
        warn_only          = WARN_ONLY,
        correction_applied = False,
        proposed_strategy  = _proposed_strategy,
        ensemble_available = ensemble_available(_shadow_successes),
        shadow_responses   = _shadow_successes,
    )

    # Provenance enrichment — copy GT pipeline labels onto FSV
    try:
        from engine.question_classifier import classify_provenance_category
        _prov_cat = classify_provenance_category(_question_type, body.prompt)
        if gt_pipeline_result is not None:
            _prov_cat   = gt_pipeline_result.provenance_category
            _prov_label = contract_provenance_label(
                _assessment, gt_pipeline_result.provenance_label, _prov_cat,
                gt_pipeline_result.cache_source_class, _time_sensitive,
            )
        elif _prov_cat in ("LIVE_WORLD_STATE", "USER_SPECIFIC_STATE", "MIXED_SYNTHESIS"):
            # Live/user data but GT pipeline didn't run → mark as requiring verification
            _prov_label = "REQUIRES_TOOL_VERIFICATION"
        else:
            _prov_label = "UNVERIFIED_MODEL_INFERENCE"
        signal = signal.model_copy(update={
            "provenance_category": _prov_cat,
            "provenance_label":    _prov_label,
        })
    except Exception as _prov_exc:
        logger.debug("Provenance enrichment failed (non-fatal): %s", _prov_exc)

    # Step 9a: Build and annotate response
    from engine.fie_config import MODEL_VERSION as _MODEL_VER
    response = MonitorResponse(
        shadow_model_results   = shadow_model_results,
        all_model_outputs      = model_outputs,
        ollama_available       = ollama_available,
        failure_signal_vector  = signal,
        archetype              = archetype,
        embedding_distance     = embedding["embedding_distance"],
        jury                   = jury_verdict,
        high_failure_risk      = signal.high_failure_risk,
        failure_summary        = failure_summary,
        fix_result             = fix_result_schema,
        ground_truth           = gt_result_schema,
        requires_human_review  = requires_human_review,
        escalation_reason      = escalation_reason_str,
        reliability            = reliability_schema,
        classifier_probability = _xgb_prob,
        model_version          = _MODEL_VER,
        config_version         = _config_ver,
        multi_turn_escalation  = multi_turn_result,
        reasoning_verification = reasoning_verification_schema,
    )

    stored_request_id = None
    response = attach_explanations_to_monitor(response, request_id=stored_request_id)
    if not is_current_admin(principal):
        response.explanation_internal = None

    # Step 9b: Signal logging
    _signal_log_id = ""
    try:
        _layers_fired: list[str]        = []
        _layer_scores: dict[str, float] = {}
        _jury_verdict_str = ""
        _jury_conf        = 0.0
        if jury_verdict and jury_verdict.primary_verdict:
            pv              = jury_verdict.primary_verdict
            ev              = pv.evidence or {}
            _layers_fired   = ev.get("layers_fired", [])
            _layer_scores   = ev.get("layer_scores", {})
            _jury_verdict_str = pv.root_cause
            _jury_conf      = pv.confidence_score

        # The signal log records the engine's PROPOSAL (pre-D-060 semantics), the
        # same values the classifier was fed, so the logged dataset stays
        # continuous: here fix_applied means "the engine proposed a correction",
        # not "the user received one". What was delivered is in the response's
        # fix_result and reliability fields.
        _proposed    = _proposed_fix_schema
        _gt_source   = gt_result_schema.source          if gt_result_schema  else "none"
        _gt_conf     = gt_result_schema.confidence      if gt_result_schema  else 0.0
        _gt_override = (
            _proposed is not None
            and _proposed.fix_applied
            and gt_result_schema is not None
            and gt_result_schema.source not in ("none", "shadow_consensus")
        )
        _gt_answer   = gt_result_schema.verified_answer if gt_result_schema  else ""
        _fix_applied = _proposed.fix_applied    if _proposed else False
        _fix_strat   = _proposed.fix_strategy   if _proposed else ""
        _fix_conf    = _proposed.fix_confidence if _proposed else 0.0
        _fix_output  = _proposed.fixed_output   if _proposed else ""
        _shadow_confs= [
            getattr(r, "model_confidence", "MEDIUM") for r in shadow_results_raw if r.success
        ]
        _shadow_texts= [r.output_text for r in shadow_results_raw if r.success and r.output_text]

        _signal_log_id = store.log_signal(
            request_id             = "",
            prompt                 = body.prompt,
            primary_output         = body.primary_output,
            shadow_outputs         = _shadow_texts,
            shadow_confidences     = _shadow_confs,
            shadow_weights         = shadow_weights,
            entropy_score          = signal.entropy_score,
            agreement_score        = signal.agreement_score,
            fsd_score              = signal.fsd_score,
            ensemble_disagreement  = bool(signal.ensemble_disagreement),
            high_failure_risk      = signal.high_failure_risk,
            classifier_probability = _xgb_prob,
            question_type          = _question_type,
            model_version          = _MODEL_VER,
            config_version         = _config_ver,
            layers_fired           = _layers_fired,
            layer_scores           = _layer_scores,
            jury_verdict           = _jury_verdict_str,
            jury_confidence        = _jury_conf,
            gt_source              = _gt_source,
            gt_confidence          = _gt_conf,
            gt_override_applied    = _gt_override,
            gt_verified_answer     = _gt_answer,
            requires_escalation    = requires_human_review and not _fallback_cleared_review,
            escalation_reason      = escalation_reason_str,
            fix_applied            = _fix_applied,
            fix_strategy           = _fix_strat,
            fix_confidence         = _fix_conf,
            fix_output             = _fix_output,
        )
    except Exception as _log_exc:
        logger.debug("Signal logging failed (non-fatal): %s", _log_exc)

    # Step 9c: Persist inference record
    try:
        stored_request_id = str(uuid.uuid4())[:12]

        if _signal_log_id:
            store.attach_request_id(_signal_log_id, stored_request_id)

        if response.explanation_external is not None:
            response.explanation_external.request_id = stored_request_id
        if response.explanation_internal is not None:
            response.explanation_internal.request_id = stored_request_id

        # Email notifications (fire-and-forget)
        try:
            from app.notifications import notify_attack_detected, notify_human_review
            _notif_tenant = principal.tenant_id
            _notif_email  = principal.subject
            _is_attack    = bool(jury_verdict and jury_verdict.is_adversarial)

            if _is_attack:
                notify_attack_detected(
                    tenant_id   = _notif_tenant,
                    attack_type = (
                        jury_verdict.adversarial_verdict.attack_type
                        if jury_verdict and jury_verdict.adversarial_verdict else "UNKNOWN"
                    ),
                    confidence  = jury_verdict.jury_confidence if jury_verdict else 0.0,
                    prompt      = body.prompt or "",
                    model_name  = body.primary_model_name,
                    request_id  = stored_request_id,
                    to          = _notif_email,
                )
            elif requires_human_review:
                notify_human_review(
                    tenant_id         = _notif_tenant,
                    request_id        = stored_request_id,
                    escalation_reason = escalation_reason_str,
                    prompt            = body.prompt or "",
                    model_name        = body.primary_model_name,
                    to                = _notif_email,
                )
        except Exception as _notif_exc:
            logger.debug("Notification send failed (non-fatal): %s", _notif_exc)

        inference_record = InferenceRequest(
            request_id    = stored_request_id,
            tenant_id     = principal.tenant_id,
            timestamp     = datetime.utcnow(),
            model_name    = body.primary_model_name,
            model_version = "monitor-v1",
            temperature   = 0.7,
            latency_ms    = body.latency_ms or 0.0,
            input_text    = body.prompt,
            output_text   = body.primary_output,
            metrics       = MathematicalMetrics(
                entropy            = signal.entropy_score,
                agreement_score    = signal.agreement_score,
                fsd_score          = signal.fsd_score,
                embedding_distance = embedding["embedding_distance"],
            ),
            human_explanation    = response.human_explanation,
            explanation_external = response.explanation_external,
        )
        store.save_inference(inference_record)
    except Exception as exc:
        logger.warning("Failed to save inference record: %s", type(exc).__name__)

    # Step 10: Update session store
    if body.session_id:
        try:
            from engine.session_store import store_turn
            store_turn(body.session_id, "user",      body.prompt,         tenant_id=principal.tenant_id)
            store_turn(body.session_id, "assistant", body.primary_output, tenant_id=principal.tenant_id)
        except Exception as _sess_save_exc:
            logger.debug("SessionStore save failed (non-fatal): %s", _sess_save_exc)

    return response


# GET /monitor/status
@router.get("/monitor/status", response_model=dict)
def monitor_status(principal: Principal = Depends(require_tenant)) -> dict:
    """Current Ollama service status and model availability."""
    from engine.ollama_service import ollama_service
    available     = ollama_service.is_available()
    active_models = ollama_service.get_available_models() if available else []
    configured    = ollama_service.models
    return {
        "ollama_running":    available,
        "configured_models": configured,
        "active_models":     active_models,
        "ready_models":      [m for m in configured if m in active_models],
        "missing_models":    [m for m in configured if m not in active_models],
    }


# GET /monitor/model-info
@router.get("/monitor/model-info", response_model=dict)
def model_info(principal: Principal = Depends(require_tenant)) -> dict:
    """Classifier version, thresholds, AUC, config version. Any authenticated tenant."""
    from engine.fie_config import (
        get_all_thresholds, get_config_version,
        MODEL_VERSION, MODEL_TRAINED, RECALIBRATION_INTERVAL,
    )
    from engine.failure_classifier import _model, CLASSIFIER_THRESHOLD

    model_loaded = _model is not None
    return {
        "model_version":           MODEL_VERSION,
        "model_trained":           MODEL_TRAINED,
        "model_loaded":            model_loaded,
        "fallback_mode":           "POET rule-based" if not model_loaded else "XGBoost",
        "auc_held_out":            {"xgboost-v2": 0.728, "xgboost-v3": 0.677}.get(MODEL_VERSION, 0.749),
        "default_threshold":       CLASSIFIER_THRESHOLD,
        "note_threshold":          (
            "Per-type thresholds (thresholds_per_type) are used in production. "
            "default_threshold is the fallback."
        ),
        "thresholds_per_type":     get_all_thresholds(),
        "config_version":          get_config_version(),
        "recalibration_interval":  RECALIBRATION_INTERVAL,
        "features": [
            "agreement_score", "entropy_score", "jury_confidence",
            "fix_confidence", "gt_confidence", "high_failure_risk",
            "fix_applied", "requires_escalation", "gt_override",
            "archetype", "jury_verdict", "fix_strategy", "gt_source",
        ],
    }


# GET /monitor/calibration

@router.get("/monitor/calibration", response_model=dict)
def get_calibration_stats(
    principal: Principal = Depends(require_platform_admin),
) -> dict:
    """Calibration statistics from all labeled signal logs of every tenant. Platform admin only."""
    return calibration_stats_all_tenants()


# GET /monitor/signal-logs

@router.get("/monitor/signal-logs", response_model=list)
def get_signal_logs(
    request:   Request,
    limit:     int = 50,
    principal: Principal = Depends(require_platform_admin),
) -> list:
    """
    N most recent raw signal logs of every tenant, for debugging and auditing.
    Platform admin only. These rows hold prompts and answers, so the read is recorded.
    """
    emit("admin.cross_tenant_read", outcome="allowed", reason="signal_logs",
         principal=principal, request=request, resource="signal_logs")
    return recent_signal_logs_all_tenants(limit=max(1, min(limit, 500)))


# POST /feedback/{request_id}
@router.post("/feedback/{request_id}", response_model=FeedbackResponse)
def submit_feedback(
    request_id: str,
    body:       FeedbackRequest,
    principal:  Principal = Depends(require_tenant),
) -> FeedbackResponse:
    """
    Ground Truth Feedback Loop — recorded inside the caller's tenant.

    A correction is stored in this tenant's answer cache, the label is written to
    this tenant's signal log, and the feedback document carries this tenant. No
    threshold is recomputed and no retraining starts: both act on every tenant
    and are platform actions, not side effects of a request.
    """
    from engine.ground_truth_cache import save_to_cache

    principal = ensure_principal(principal)
    scope     = TenantScope(principal)
    store     = TenantStore(scope)

    # Only the caller's own record. A platform admin has no cross-tenant write.
    record = store.get_inference(request_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"Inference '{request_id}' not found for this account",
        )

    cache_updated = False
    if not body.is_correct and body.correct_answer:
        cache_updated = save_to_cache(
            question        = record.input_text,
            verified_answer = body.correct_answer.strip(),
            source          = "user_feedback",
            confidence      = 1.0,
            scope           = scope,
            source_class    = "tenant_feedback",
        )
        logger.info("GT cache updated from feedback | request_id=%s", request_id)

    # Update this tenant's signal log with the labeled outcome
    sig_log = None
    try:
        sig_log = store.find_signal_log(request_id)
        if sig_log:
            fie_flagged   = sig_log.get("high_failure_risk", False)
            fie_corrected = sig_log.get("fix_applied", False)
            fie_was_correct = (not fie_corrected) if body.is_correct else fie_flagged
            store.label_signal(sig_log["log_id"], fie_was_correct, body.correct_answer or "")
    except Exception as _fe:
        logger.debug("Signal feedback update failed (non-fatal): %s", type(_fe).__name__)

    store.save_feedback({
        "request_id":     request_id,
        "submitted_by":   principal.subject,
        "submitted_at":   datetime.utcnow().isoformat(),
        "is_correct":     body.is_correct,
        "correct_answer": body.correct_answer or "",
        "notes":          body.notes or "",
        "question":       record.input_text,
        "model_answer":   record.output_text,
        "model_name":     record.model_name,
    })

    # Counted for a later, reviewed retraining design. Nothing is triggered here.
    try:
        from engine.retraining.buffer import add_to_buffer
        if sig_log:
            add_to_buffer(
                log_id         = sig_log.get("log_id", ""),
                request_id     = request_id,
                is_failure     = not body.is_correct,
                correct_answer = body.correct_answer or "",
                tenant_id      = principal.tenant_id,
            )
    except Exception as _buf_exc:
        logger.debug("Retraining buffer update failed (non-fatal): %s", type(_buf_exc).__name__)

    return FeedbackResponse(
        status        = "received",
        request_id    = request_id,
        cache_updated = cache_updated,
        message       = (
            "Thank you. The correct answer has been saved and will be used "
            "to verify future similar questions."
            if cache_updated else
            "Feedback recorded. Thank you for helping improve the system."
        ),
    )

