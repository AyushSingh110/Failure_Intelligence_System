# EXECUTION_023 — security hotfix: server, deploy and CI (WP-023)

| | |
| --- | --- |
| Work package | WP-023 (PLAN_PROGRAM_TOOL_SURFACES §4, Phase 1), approved by the owner on 2026-12-28 |
| Scope | Server (`app/`, `config.py`), Space deploy, CI. **No `fie/` detection file and no `engine/` file was touched** |
| Status | **COMPLETE locally.** The enforcing pip-audit and the pinned actions run first in CI after the owner commits |
| Commit status | **NOT COMMITTED.** Nothing staged, pushed, tagged, published or deployed |
| Date | 2026-12-28 |
| Branch / HEAD | `rebuild/wp-001-eval-harness` / `e67e141` |
| Canonical baseline | `BL-0002_pair-v6.3b_fie-70de7053`, unchanged |
| Decisions | D-078, D-082, D-083, D-086 (approved with the WP, recommended answers) |
| Network used | Approved for this stage only: read-only `gh api` lookups of action tags; one local `pip-audit` run against `requirements.txt` |
| Evidence | `docs/fie_rebuild_2026/evidence/WP023/` |

Labels: **measured** (here, in the evidence), **inferred**.

---

## A. What changed

| File | Change |
| --- | --- |
| `app/body_limit.py` | New. Pure ASGI middleware. A declared `Content-Length` over the cap gets 413 before the body is read; a malformed or negative one gets 400; streamed bytes are counted, so a chunked body or a lying `Content-Length` is cut off at the cap with 413. Cap from `MAX_REQUEST_BODY_BYTES`, default 1 MiB; invalid or ≤0 values use the default. Non-HTTP scopes pass through |
| `app/main.py` | Registers the middleware before `CORSMiddleware`. Starlette runs the last-added middleware first, so a request passes the logging/security-headers middleware, then CORS, then the size check; CORS wraps the size check so a browser can read the 413. (Corrected 2026-12-29: this row first said "outermost of the app's own middleware", which was wrong; behaviour is unaffected) |
| `app/limiter.py` | `client_address()`: `X-Forwarded-For` is ignored unless `FIE_TRUSTED_PROXY_HOPS` (0–10) is set; then the entry the N-th trusted proxy wrote is used (counted from the right, all header lines joined), and it must parse as an IP address, otherwise the socket address is used. `rate_key` uses it for unauthenticated requests (authenticated requests stay keyed by tenant). New bounded `SlidingWindowLimiter` |
| `app/auth.py` | `increment_usage` is atomic: one conditional `$inc` under `calls_used < limit`; a missing counter is created first under an `$exists: false` filter. Before: read, compare, write (racy) |
| `app/routes/monitor.py` | Quota is charged **before** the pre-flight scan (429 when over; no scan runs). The guard **fails closed** (D-078): an exception, or `scan_failed` without a block, returns 503 and logs `SERVER_PREFLIGHT_UNAVAILABLE`. Before: both were let through |
| `app/routes/admin.py` | `POST /admin/guard/config` refuses any `scan_threshold` with 403, writes nothing and emits `admin.config_change` outcome `refused` (D-082). The `block_enabled` switch (warn-only emergency control) is kept |
| `config.py` | Unused `cors_origins = ["*"]` removed (the live CORS list was already explicit) |
| `app/demo_guard.py` | New. Length cap (8,000 chars) and sliding-window limits for the Gradio demo: per client when a trusted proxy count is set, otherwise one looser shared budget (D-086) |
| `deploy/huggingface/space_app.py` | Scan and both feedback buttons go through `demo_guard`; `demo.queue(default_concurrency_limit=4, max_size=64)` |
| `.github/workflows/*.yml` | All 21 `uses:` lines pinned to full commit SHAs with the tag as a comment (D-083). `pip-audit==2.10.1`, enforcing (no `|| true`), ignoring only the reviewed list |
| `.github/pip-audit-known.txt` | New. 50 accepted IDs (1 pre-existing + 49 found today), each with package, version and fixed-in versions, pending WP-032 |
| `.env.example` | Documents `MAX_REQUEST_BODY_BYTES`, `FIE_TRUSTED_PROXY_HOPS` and the `FIE_DEMO_*` settings |
| `tests/security/test_wp023_hotfix.py` | New, 38 tests, no network |

**Unchanged:** every file under `fie/`, `engine/`, `storage/`, `evals/`; models; `pyproject.toml`.
The `patterns.py:94` regex, `VALIDATED_VERIFIERS` and the warn-only monitor are untouched.

## B. Acceptance criteria (plan row WP-023)

| Criterion | Result |
| --- | --- |
| 413 on oversize bodies | **Measured.** Declared, chunked and lying-`Content-Length` bodies over the cap get 413 before the handler runs; malformed length → 400 |
| Spoofed `X-Forwarded-For` does not reset a limit | **Measured.** 31st request with a fresh spoofed header each time → 429; split over several header lines → still the proxy-written entry |
| N+1 concurrent requests → exactly N scanned | **Measured.** Statuses `[200]*N + [429]`, scan count N; a race test where every reader sees the same counter admits exactly the remainder |
| Scanner raise → blocked/503 | **Measured.** Raise → 503; `scan_failed` allowed through → 503; `scan_failed` and blocked → the block response |
| Admin threshold write refused | **Measured.** 403, threshold unchanged, `refused` event; a combined threshold + switch write is refused whole |
| Gradio length cap and rate limit | **Measured** on `demo_guard`; wiring into `space_app.py` checked by source test. Gradio's injection of `gr.Request` was **not** run (Gradio is not installed locally) |
| Actions pinned; enforcing pip-audit | **Measured** by tests on the workflow files; 0 unpinned `uses:`; audit with the list exits 0 ("74 ignored") |
| BL-0002 identical | **Measured.** 11/11 record files byte-identical; counts match (§C) |

## C. Tests and eval

| Run | Result |
| --- | --- |
| Before (`e67e141`, clean) | 1,818 tests, 0 failed, 0 errors, 24 skipped |
| After (final tree) | 1,856 tests, 1 failed, 0 errors, 24 skipped. The one failure is the tripwire `test_detector_source_files_are_untouched`, which fails by design while `app/` is uncommitted and passes after the commit |
| New tests | 38 in `tests/security/test_wp023_hotfix.py` |
| Mutation checks | Three deliberate defects, each caught: read-then-write quota (1 failed), body cap removed (2 failed), quota charged after the scan (2 failed). Files restored; clean tree passes |
| Ruff (CI flags) | Passes |
| Canonical eval, after | (failure-engine, Python 3.10.19, scikit-learn 1.7.2, xgboost 3.2.0): standard counts match; 11/11 per-prompt record files byte-identical to BL-0002. `canonical=False` only because `app/` and other measured paths are uncommitted, which the harness refuses by design |

## D. Dependency audit (D-083)

pip-audit found **74 findings, 49 unique IDs, in 12 packages** (`evidence/WP023/dependency_audit.md`):
pyjwt 22, starlette 14, orjson 8, langgraph-checkpoint 6, pymongo 5, requests 4, langchain-core 3,
langgraph 3, langgraph-sdk 3, soupsieve 3, python-dotenv 2, deep-translator 1.

Flipping straight to blind enforcement would fail every CI run; upgrading starlette/fastapi, pyjwt
and the langgraph stack is a behaviour change beyond a hotfix. So CI now **enforces against an
explicit, annotated list**: any new finding fails the build, and each accepted ID carries its
fix version. The upgrades are proposed as **WP-032**. 43 of the 49 IDs have a fixed release; 6 have
none listed (orjson 4, deep-translator 1, pyjwt `PYSEC-2025-183`).

## E. Review

An ECC security-reviewer agent reviewed the diff read-only.

| Finding | Action |
| --- | --- |
| With a trusted proxy set, `X-Forwarded-For` split over several header lines let a client choose the entry | Fixed: all lines joined via `getlist` before counting; test added |
| Behind the HF proxy without a hop count, every demo user shares one per-client budget, so one user can lock out all | Fixed: without a trusted hop count the demo uses a looser shared budget (240 scans/min, 30 feedback/min) instead of a per-client one |
| Pre-existing, left open: the Playground guard fails open and ignores `scan_failed`; a quota-check exception fails open; `deploy/huggingface/app.py` has no limits (not the shipped entry point); `engine/fie_config.load_from_db` lacks `global _scan_threshold` | Listed in §F |

I also corrected one comment of my own in `admin.py` that overstated what the switch guarantees.

## F. Not done, and open

- **WP-032 (proposed): dependency upgrades** for the 43 IDs that have a fix; the 6 without one need a
  replace-or-accept decision.
- **HF Space:** confirm the proxy hop count before setting `FIE_TRUSTED_PROXY_HOPS`; until then the shared budget applies. Gradio's `gr.Request` injection is untested locally.
- **Trusted publishing** on PyPI: owner action (D-083); the publish workflow still uses a token.
- **Live Mongo** may hold a persisted threshold override; check `guard_config` once.
- **Pre-existing fail-opens:** Playground guard; quota-check exception in `/monitor`.
- **`engine/fie_config.load_from_db`** missing `global _scan_threshold` (engine change; out of scope).
- **ReDoS fuzz of the other layers** was suggested for WP-023 in the plan; not done here (test-only item, still open before WP-027).
