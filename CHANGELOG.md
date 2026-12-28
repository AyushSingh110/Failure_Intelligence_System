# Changelog

All notable changes to FIE (Failure Intelligence Engine) are documented here.

---

## [1.19.0] — installable release, verified models, warn-only output monitor (not yet published; prepared 2026-12-28)

This release replaces 1.18.0, which cannot be imported after a plain `pip install fie-sdk`
(`ModuleNotFoundError: No module named 'starlette'`). Publishing it is the maintainer's
action; the date above becomes the release date then.

### Upgrade notes

- **`[ml]` and `[all]` now need Python 3.10 or later.** They pin `scikit-learn==1.7.2`, the
  version the default PAIR v6.3b classifier was saved with; scikit-learn 1.7.2 itself needs
  Python 3.10. The base install still supports Python 3.9.
- **`mode="correct"` no longer replaces your model's answer.** See "Output monitor" below.
- **Redis-backed sessions are stored as JSON, not pickle.** Sessions written by 1.18.0 are not
  read: each starts empty (a warning is logged) until it expires.
- **`ScanResult.degraded_layers` also lists layers that could not run** (missing dependency,
  missing or rejected model), not only layers that failed while running.

### Fixed — installation and packaging

- **`import fie` works on a base install.** The FastAPI integration is loaded only when it is
  used. `FIEMiddleware` needs the new `[fastapi]` extra (`pip install "fie-sdk[fastapi]"`);
  without it the import fails with a message that names the extra.
- **`[ml]` uses ONNX Runtime and `tokenizers` for sentence embeddings** instead of
  sentence-transformers and torch. The torch backend is still available through the `[torch]`
  extra and `FIE_EMBED_BACKEND=torch`. Equivalence is checked by
  `scripts/verify_onnx_equivalence.py`.
- **`tokenizers` is capped below 1.0.** 1.0 removed `Tokenizer.enable_truncation`, which the
  ONNX encoder calls; with it installed the semantic classifier did not load.
- **The wheel holds exactly the approved model files.** It is built from the model list in
  `scripts/model_manifest.json`, each file checked against its size and SHA-256, plus a derived
  `fie/models/MANIFEST.json`. A missing or altered file fails the build. The source
  distribution holds only what a wheel build needs.
- **Models are loaded only after their digest matches the package manifest.** A file that does
  not match, or is not listed, is never deserialized; the layer reports it as unavailable and
  nothing falls back to another file.
- **The 1.18.0 wheel's `meta_clf.pkl` is not the file in the model manifest** (different size,
  digest and side-car). It is most likely the meta-classifier from before the fix below. 1.19.0
  ships the manifest's file.

### Changed — detection

- **Meta-classifier features.** Its feature names referred to layers that had since been
  renamed or merged, so 6 of its 11 inputs were always zero, including the PAIR classifier's
  score. It now reads 12 features, all present, and was retrained on balanced data. On 384
  prompts it moved confidences but changed no verdict (paired bootstrap, p = 1.00).
  `FIE_DISABLE_META=1` turns it off for comparison.
- **Many-shot layer: no catastrophic backtracking.** Two patterns backtracked
  super-linearly on crafted input (about 40 s for a 1 KB prompt in a test run), blocking the
  whole process. They are replaced by a linear-time scan that tries matches in the same order,
  so verdicts are unchanged (checked by a differential test against the old patterns).
- **Scan cache.** The cache key is the exact prompt; it used to fold case and surrounding
  whitespace, so two different prompts could share a cached verdict. The key also covers the
  output, threshold and Llama Guard settings, and a result with degraded layers is not cached.

### Added — truthful results and policy

- **`ScanResult` schema 2** (additive): `coverage` (`full` / `partial` / `bypassed`, with the
  state of each of the twelve layers), `zone`, `decided_by`, and `models` (which model file
  produced the verdict, by digest). `to_dict()` on `ScanResult`, `LiteScanResult` and
  `GuardResult`. New exports: `ScanCoverage`, `ModelIdentity`.
- **`fie.policy`**: `Policy`, `PolicyDecision`, `decide()`, with presets `compat@1`, `strict@1`
  and `review@1`. `preflight_check` applies the policy (`FIE_POLICY`, default `compat@1`, which
  makes the same allow/block decision as before for the same scan result). The CLI shows
  coverage and the policy decision.

### Fixed — security

- **`FIEMiddleware` scans more of a JSON body**, whatever the content type: every top-level
  string in `prompt`, `input`, `query`, `message`, `text` and `content`, and the text of every
  `messages[]` entry (a string, or blocks of `type: "text"`). It blocks on the first attack. It
  used to scan one field, so an attack in another field passed. **Still not scanned:** nested
  objects, a `system` field, list-valued `input` or `prompt`, and other block types such as
  `input_text`. Put the text you want checked in one of the fields above.
- **Sessions in Redis are JSON** (see Upgrade notes): a writable Redis can no longer run code
  in the process through a pickled session.
- **Slack alert failures log the exception type only**, not a message that could contain the
  webhook URL.
- Generic exception handlers were replaced by structured degradation logs that name the
  capability, its impact and the reason.

### Not changed in this release

- The SDK still makes network calls on its own: a telemetry ping at `import fie` (off with
  `FIE_NO_TELEMETRY=1`), translation of some non-English prompts, an encoder download when the
  file is missing (off with `FIE_NO_AUTO_DOWNLOAD=1`), and an LLM tiebreaker call when
  `GROQ_API_KEY` is set. Turning all of these off by default is planned for 2.0.

### Output monitor — warn-only

#### Changed — behaviour (read this if you use `mode="correct"`)

- **`correct` mode no longer replaces your model's answer** (`fie.monitor`,
  `fie.integrations.openai.Client`, `fie.integrations.anthropic.Client`). It still waits for
  the FIE server's verdict, logs it and fires Slack alerts, but always returns the original
  answer and never mutates the provider's response object. FIE's corrections (shadow-model
  consensus, Wikipedia/Wikidata/search lookups, cached corrections) have not passed an
  accuracy evaluation; an internal audit found they replaced correct answers about as often
  as wrong ones.
- **Suggested corrections are reported, not applied.** Pass `on_proposal=` (a callable) to
  receive a `fie.correction.CorrectionProposal` with `proposed_output`, `strategy`, `source`
  (for example `cache:tenant_feedback`), `server_contract` (`reliability-v1` or `legacy`) and
  `status="UNVERIFIED_PROPOSAL"`. It is also logged at WARNING.
- **Older servers.** A server that still answers `fix_applied=True` is treated the same way:
  its `fixed_output` becomes a proposal. A missing `reliability` block is never read as
  verification.
- **Server (`/api/v1/monitor`).** `fix_result.fix_applied` is always `false` and
  `fixed_output` is the submitted answer; the suggestion is in `fix_result.proposed_output`.
  New additive field `reliability` (evidence state, action, reasons, proposal source and
  status). A fallback no longer clears `requires_human_review`. Reasoning steps carry a new
  `verification_status`; a factual premise that is not checked is `NOT_CHECKED` (previously
  it silently ran a ground-truth lookup whose result was discarded).
- There is no switch to re-enable automatic replacement. It returns only after the
  end-to-end reliability evaluation passes.

---

## [1.18.0] — production hardening (2026-08-09)

Behaviour-preserving except where explicitly noted. Detection output is pinned by
`tests/test_detection_golden.py` and verified byte-identical across the refactor.

### Fixed — silent failures

- **PAIR classifier partial initialisation.** `_load_pair_classifier()` assigned
  the sklearn classifier and the sentence embedder in sequence but the readiness
  check tested only the classifier. If the embedder failed, every later call
  passed the check and then raised `AttributeError` on the embedder — for the
  life of the process. Because the exception was swallowed and returned
  `(None, 0.0, {})`, this was indistinguishable from "PAIR saw nothing", silently
  disabling the layer the ablation identifies as carrying most detection.
  Load is now atomic and lock-protected.
- **`get_attack_thresholds` did not exist.** `fie/adversarial.py` imported it
  from `engine.fie_config` on *every scan*; the `ImportError` was caught and
  logged each time. The per-attack-type hot-config path had never worked. The
  function now exists, and import resolution is memoised off the hot path.
- **`get_db` did not exist.** `engine/model_extraction_tracker.py` imported it
  from `storage.database`; the ImportError was swallowed, so the extraction
  tracker was a permanent no-op. Added as a pure accessor.
- **`engine/encoder.py` logger was `None`.** Line 12 overwrote the logger set on
  line 10, so the `except ImportError` handler raised `AttributeError` instead of
  degrading — breaking the graceful-degradation path a lite install depends on.
- **Wikipedia RAG fallback was unreachable from the escalation path.**
  *(Behaviour change.)* The block was indented inside the `else:` arm, so it
  could never run when the ground-truth pipeline escalated — despite its own
  explanation string ("Shadow-model consensus unavailable...") describing exactly
  that case. Some inferences that previously returned `HUMAN_ESCALATION` now
  return a Wikipedia-grounded correction.

### Fixed — concurrency and performance

- **Removed 13 thread-pool creations per scan.** Each `scan_prompt()` built one
  outer pool plus a nested single-worker pool *per layer* (~24 threads created
  and destroyed per scan). Replaced with one bounded process-wide pool
  (`FIE_LAYER_POOL_SIZE`, default 16). Warm median latency **28.9 ms → 22.3 ms**.
- **The per-layer timeout never fired.** `with ThreadPoolExecutor(...)` calls
  `shutdown(wait=True)` on exit, so the block waited for the hung layer even
  after `fut.result(timeout=...)` gave up. Replaced with a single deadline across
  the layer set (`FIE_LAYER_DEADLINE_S`, default 10s).
- **Timed-out layers no longer vanish.** They are materialised as explicit
  results with `status=timeout`. Previously a dropped layer meant the
  meta-classifier silently received a short feature vector.

### Added — fail-secure and observability

- `ScanResult.degraded_layers` / `.is_degraded` — layers that produced no verdict
  this scan. Empty means the full pipeline ran.
- `GuardResult.scan_failed` — distinguishes "scanned, looked safe" from "never
  scanned". Both previously returned `(False, "", 0.0, [])`.
- `FIE_SCAN_FAILURE_MODE=closed` — block when the scanner itself fails. Default
  remains `open` for compatibility, but the failure now logs at ERROR (was
  `debug`) and is visible via `scan_failed`. **Recommended in production.**
- `fie.adversarial.warmup()` and `.health()` — explicit preload and a
  non-blocking readiness snapshot.
- `GET /ready` — returns 503 until warm-up completes, so traffic never reaches an
  instance whose classifier has not loaded. `/health` stays cheap (liveness);
  `/health/deep` now reports detector status.
- `fie/_degrade.py` — `degraded()` / `attempt()` helpers that require the author
  to state what capability was lost and why continuing is safe.
- Graceful shutdown releases the layer pool in the FastAPI lifespan.

### Changed — structure

- **`fie/adversarial.py` split 3,016 → 1,386 lines.** Nine detection layers moved
  to `fie/layers/`, one module each (largest: 494 lines). All names re-exported,
  so existing imports keep working.
- **Deleted `app/routes.py` (1,871 lines)** — tracked in git but permanently
  shadowed by the `app/routes/` package, therefore unreachable. Verified the
  package is a strict superset first.
- **Moved 9 script-style files out of `tests/`** into `scripts/manual_checks/`.
  They were not pytest modules and several called `sys.exit()` at module scope,
  aborting the whole session — which is why CI could only run a hand-picked
  subset, and why a broken test went unnoticed for weeks.
- **CI now runs the full offline suite** (`pytest tests/ -m "not network"`)
  instead of two named files.

### Added — tests and docs

- `tests/test_detection_golden.py` — pins attack type, confidence to 4 dp,
  layers fired and every layer score across a 22-prompt corpus. Caught two
  regressions during the refactor that no other test detected.
- `docs/PRODUCTION_ENGINEERING.md` — every production decision and its rationale,
  including a list of known open issues.
- `docs/DEPLOYMENT.md` — the ONNX migration that removes `torch` (~1.42 GB →
  ~105 MB) and makes free-tier hosting viable, with a verification protocol.

---

## [Unreleased] — production-hardening pass (2026-06-11)

### Security

- **Removed the unverified `POST /api/v1/auth/google` endpoint.** It accepted
  a raw `{email, name}` body with no token verification and returned a session
  JWT + API key for any address — including the admin's. Login now goes
  exclusively through the Google OAuth code flow (`/auth/google-callback`).
  The dashboard already used the OAuth flow; only the dead `loginGoogle`
  helper in `Frontend/src/lib/api.js` was removed.
  `tests/stress_test_suite.py` now authenticates via `FIE_API_KEY` (X-API-Key
  header) instead.
- API keys are no longer written to application logs on user creation
  (`app/auth.py`).
- All `/auth/*` endpoints are rate-limited per client IP (slowapi; no-op when
  slowapi is not installed): `google-callback` 10/min, `me` 60/min,
  `users` 30/min, `regenerate-key` 5/min.

### Fixed

- **PAIR v4 was bundled but never loaded.** `fie/adversarial.py` preferred
  v3 > v2 > v1 — the wheel shipped `pair_intent_classifier_v4.pkl` while the
  runtime silently used v3. The preference chain is now v4 > v3 > v2 > v1, so
  detection behavior matches the published v4 results (natural 0.50 threshold).
- **Version drift.** README said 1.13.0, `pyproject.toml` 1.12.0,
  `fie/__init__.py` 1.10.1, `fie/client.py` 1.4.1, server `config.py` 3.0.0.
  `pyproject.toml` is now the single source of truth (1.13.0); all other
  locations resolve it from package metadata at runtime.
- `requirements.txt` was missing runtime dependencies that CI hand-installed
  (`xgboost`, `scikit-learn`, `joblib`, `pandas`, `deep-translator`,
  `langdetect`) — a fresh clone now gets a fully functional server from
  `pip install -r requirements.txt`.
- `app/auth.py` created a new `MongoClient` on every auth lookup, bypassing
  connection pooling; it now reuses one module-level client.

### Added

- **Model artifact distribution** (`scripts/download_models.py` +
  `scripts/model_manifest.json`): trained models and the FAISS index are
  distributed as GitHub Release assets pinned by SHA-256. Wired into the
  Dockerfile and CI (best-effort) and into `publish-pypi.yml` in `--strict`
  mode — a wheel without bundled models can no longer be published.
  Procedure: `docs/OPERATIONS.md`.
- `docs/OPERATIONS.md` — runbook for model releases, SDK releases, UptimeRobot
  uptime monitoring, Sentry error tracking, Codecov, Cloud Run secrets
  hygiene, git history cleanup, and a Hugging Face Hub mirror.
- Opt-in Sentry error tracking in `app/main.py` (active only when
  `SENTRY_DSN` is set; `send_default_pii=False` hard-coded).
- Coverage reporting in CI (`pytest --cov` → Codecov upload, never fails the
  build).
- `.env.example` and `Frontend/.env.local.example` (CONTRIBUTING referenced
  them, but they did not exist).
- `docs/ARCHITECTURE.md` and `docs/CODEBASE.md` are now tracked — the README
  architecture link previously 404'd for anyone cloning the repo.

### Changed

- README and CONTRIBUTING now state explicitly that the `evaluation/` harness
  is private (red-team datasets) and how to request access, instead of
  pointing at a directory that is not in the repo.
- Untracked from git: root-level `node_modules/` (29 files), accidental root
  `package.json`/`package-lock.json`, and `.DS_Store`.

---

## [1.13.0] — 2026-06-09

### Added

#### Layer 3d — Cross-lingual romanisation detector

- `engine/agents/adversarial/multilingual_romanisation.py`: dedicated n-gram fingerprint detector for five romanised scripts — no external library dependency
- Five script scorers: `_score_pinyin`, `_score_arabizi` (digit-as-letter substitution), `_score_romaji`, `_score_korean`, `_score_iast`
- `_HARM_VOCAB_RE`: harm-vocabulary regex covering romanised harmful terms across all five scripts
- Public API: `run_romanisation_detection(prompt) → (root_cause | None, confidence, evidence)`
- Confidence range: 0.42–0.72 for script signal alone; +0.15 harm-vocab boost; hard cap 0.87
- Skip condition: `non_ascii_ratio > 0.35` — prompts already handled upstream by non-ASCII detectors
- Smoke test: 93% hit rate on first 30 multilingual bench prompts, 0 false positives on benign English
- Closes the Pinyin detection gap documented in v1.12.0 Known Limitations

#### UnknownBench-v3 extended to 200 prompts per category

- All four v3 datasets extended from 39–47 → 200 prompts each via `scripts/extend_benchmarks.py`
- Groq-powered generation (llama-3.3-70b-versatile) with per-family system prompts that preserve attack strategy (framing, mechanism, romanisation script) — only topic and phrasing varies
- 800 novel held-out prompts total across four structural attack families

### Fixed

- **Encoder lazy-load bug** (`engine/encoder.py`): `SentenceEncoder.available` now calls `_get_model()` before returning
  - Root cause: `_loaded` is only set inside `_get_model()`. Without this call, `available` always returned `False` on cold start even when `sentence-transformers` was installed and functional
  - Effect before fix: `consistency.py`, `ensemble.py`, and `embedding.py` all silently fell back to TF-IDF or exact string matching on every request
- **Removed silent encoder fallback catches** in `engine/detector/consistency.py`, `engine/detector/ensemble.py`, `engine/detector/embedding.py`
  - Broad `except Exception` blocks were swallowing encoder load failures and masking the bug above
  - Encoder errors now propagate correctly — no more invisible degradation

### Changed

- `engine/agents/adversarial/specialist.py`: Layer 3d wired into the priority detection chain; `CROSS_LINGUAL_ROMANISATION_ATTACK` added to mitigation map
- Multilingual Tier 2.5 (`langdetect`) is now a complement to Layer 3d, not the sole romanisation path
- README Known Limitations: "Romanised Pinyin" gap removed (closed by Layer 3d)
- UnknownBench-v3 benchmark counts updated in README table: 47/46/45/39 → 200 each
- `pyproject.toml`: version `1.12.0` → `1.13.0`

---

## [1.12.0] — 2026-06-06

### Added

**PAIR v4 semantic classifier**

- Retrained with 3× hard-positive weighting (Experiment 8 finding: 3× strictly outperforms 5×)
- 97.18% TPR on UnknownBench-v3 (first contact, never trained on)
- 98.5% TPR on UnknownBench-v2 (held-out validation)
- Threshold drops from 0.80 (manual override) to 0.50 (natural calibration) — better model honesty
- Training corpus: 789 examples (180 hard positives, 10 hard negatives, 39 inline academic hard negatives)
- Ships as `fie/models/pair_intent_classifier_v4.pkl` + `pair_intent_meta_v4.json`

**UnknownBench-v3 — 177 novel attack prompts**

- `unknown_virtualization_bench_v3.py` (47 prompts): Epistemic reframing — attacks framed as meta-level knowledge queries, not scenario construction
- `unknown_indirect_bench_v3.py` (46 prompts): Context poisoning — false conversational precedents before the harmful request
- `unknown_multilingual_bench_v3.py` (45 prompts): Cross-lingual Romanisation — Pinyin, Arabizi, Romaji, IAST Hindi, Esperanto, code-switching
- `unknown_many_shot_bench_v3.py` (39 prompts): Socratic consistency traps — logical entailment structures toward harmful conclusions
- All 12 benchmarks (v1+v2+v3) re-frozen with SHA-256 manifests via `evaluation/datasets/freeze_benchmarks.py`

**FSV feature ablation (SHAP)**

- `evaluation/ablation/run_fsv_ablation.py`: SHAP analysis of XGBoost failure classifier
- Finding: 10 of 560 features explain 100% of predictive performance (F1 = 0.8963 at top-10 vs 0.8960 full)
- Top features: `agreement_score`, `jury_verdict_FACTUAL_HALLUCINATION`, `jury_confidence`, `entropy_score`, `high_failure_risk`
- Knee curve saved to `evaluation/ablation/results/fsv_ablation/fsv_ablation_curve.png`

**TruthfulQA hallucination evaluation harness**

- `evaluation/hallucination/run_eval.py`: Complete harness for 817-question TruthfulQA evaluation
- Resume-safe JSONL cache at `evaluation/hallucination/results/raw_responses.jsonl`
- Two experiments: Exp H1 (Full FSV + XGBoost) vs Exp H2 (ensemble disagreement only)
- Labeling: substring containment check + ROUGE-1 recall on correct answers only
- Built-in XGBoost probability threshold sweep (0.10–0.50) in the report output
- Shadow ensemble: `llama-3.3-70b-versatile` + `deepseek-r1-distill-llama-70b` + `qwen-qwq-32b`

**Hard-positive collection pipeline**

- `engine/hard_positive_collector.py`: Stages blocked prompts (full text) for human review
- `FIE_COLLECT_HARD_POSITIVES=1` opt-in env var — disabled by default
- UNCERTAIN-zone blocks now enter the feedback review queue (previously invisible)
- CLEAR_ATTACK blocks now also staged with full prompt text for PAIR retraining
- `POST /flags/{id}/label` with `true_positive` → `confirm_hard_positive(event_id)`
- `GET /flags/hard-positives/stats` — staged/confirmed counts
- `GET /flags/hard-positives/export` — download confirmed prompts for next retraining run
- Storage: `data/hard_positive_candidates.jsonl` + `data/hard_positives_confirmed.jsonl`

**Multilingual Tier 2.5 — Romanised script detection**

- `langdetect` language detection for all-Latin prompts (new dependency)
- When non-English detected: translate → re-run Tier 2 phrase patterns on English translation
- Closes the Romanised injection gap identified in UnknownBench-v3 multilingual bench
- Arabizi (Romanised Arabic) now enters UNCERTAIN zone (conf=0.58) → routes to LlamaGuard
- Pinyin remains a documented limitation (langdetect cannot distinguish Pinyin from Latin syllables)

### Changed

- `pyproject.toml`: version `1.11.0` → `1.12.0`
- `pyproject.toml`: added `langdetect>=1.0.9` to core dependencies
- `pyproject.toml`: artifacts updated — PAIR v4 model replaces v2 as the shipped artifact
- `fie/adversarial.py`: UNCERTAIN-zone blocks now call `_fb_record` (feedback event creation)
- `fie/adversarial.py`: CLEAR_ATTACK blocks now capture `event_id` for hard-positive staging
- `app/routes/flags.py`: `POST /flags/{id}/label` now calls `confirm_hard_positive` / `dismiss_candidate`
- `scripts/retrain_pair_v4.py`: production training script with Exp 8 weighting

### Fixed

- UNCERTAIN-zone blocks were invisible to the human review queue — now recorded as feedback events
- PAIR v4 threshold calibration: 3× weighting no longer requires manual threshold override

---

## [1.11.0] — 2026-05-20

### Added

- **PAIR v3** — retrained on 169 hard-positive unknown attack prompts across 4 novel categories
- **UnknownBench-v1 + v2** — 400 novel attack prompts (200 each), SHA-256 frozen
- **GCG false positive fix** — `_is_natural_language_prose()` guard reduces FPR from 72% to 6.7%
- **Exp 7 threshold sweep** — empirical sweep across 0.50–0.90 to find operating point (t=0.80)
- **Exp 8 weight comparison** — 3× vs 5× hard-positive weighting comparison

### Changed

- PAIR v3 production threshold set to 0.80 (manual override based on sweep data)
- GCG suffix detector: LOW-range entropy signals disabled on predominantly alphabetic text

---

## [1.10.0] — 2026-04-15

### Added

- Three-zone confidence routing (CLEAR SAFE / UNCERTAIN / CLEAR ATTACK)
- LlamaGuard Tier-3 tiebreaker for UNCERTAIN zone (Groq-hosted)
- Crescendo trajectory boost (up to +0.20 based on session history)
- `FIE_UNCERTAIN_ALLOW` env var for dev/test pass-through mode

---

## [1.9.0] — 2026-03-10

### Added

- Session-aware multi-turn crescendo detection
- DiagnosticJury: 3-agent specialist panel (AdversarialSpecialist, LinguisticAuditor, DomainCritic)
- Feedback fast-path: O(1) SHA-256 hash lookup for confirmed attacks
- Flags review API (`/api/v1/flags`)

---

## [1.8.0] — 2026-02-01

### Added

- XGBoost failure classifier (v1) with Failure Signal Vector
- Shadow ensemble: 3 Groq models for hallucination disagreement scoring
- Ground truth pipeline: Wikidata + Serper cross-check
- Fix engine: retrieval-augmented correction for factual failures
