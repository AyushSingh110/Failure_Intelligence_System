# EXECUTION_032 — dependency upgrades for the WP-023 audit findings (WP-032)

| | |
| --- | --- |
| Work package | WP-032 (proposed in EXECUTION_023 §F), approved by the owner on 2026-12-28 ("go with WP-032") |
| Scope | `requirements.txt`, the Space requirements, the accepted-vulnerability list, CI comment, tests. **No `fie/`, `engine/`, `app/`, `storage/` or `evals/` file changed** |
| Status | **COMPLETE locally.** CI's first run on the new pins happens after the owner commits |
| Commit status | **NOT COMMITTED.** Nothing staged, pushed or deployed |
| Date | 2026-12-28 |
| Branch / HEAD | `rebuild/wp-001-eval-harness` / `8ab8672` |
| Canonical baseline | `BL-0002_pair-v6.3b_fie-70de7053`, unchanged |
| Decisions | D-087 (langgraph stack upgraded here), D-088 (IDs with no published fix stay accepted with a reason) |
| Network used | Approved for this stage: PyPI metadata lookups; downloads of the upgraded packages into throwaway venvs in the scratch folder; one pip-audit run. The default Python env and `failure-engine` were not modified |
| Evidence | `docs/fie_rebuild_2026/evidence/WP032/` |

Labels: **measured** (here, in the evidence), **inferred**.

---

## A. What changed

| Package | Before | After | Why this version |
| --- | --- | --- | --- |
| fastapi | 0.115.6 | **0.162.5** | Newest that supports Python 3.10 (0.162.6+ need 3.11) and allows starlette ≥1.3.1 |
| starlette | 0.41.3 (transitive) | **1.7.0** (now explicit) | 7 IDs, fixes up to 1.3.1; newest supporting 3.10 (1.8+ need 3.11) |
| PyJWT | 2.10.1 | **2.15.1** | 16 fixable IDs, fixes up to 2.15.0 |
| pymongo | 4.15.0 | **4.18.3** | 5 IDs, fixes up to 4.18.3; also the newest supporting 3.10 |
| requests | 2.32.3 | **2.34.2** | 2 IDs, fixes up to 2.33.0 (also in the Space requirements) |
| python-dotenv | 1.0.1 | **1.2.5** | 1 ID, fixed in 1.2.2 |
| langgraph | 0.2.76 | **1.2.25** | 2 IDs; its metadata requires langgraph-checkpoint ≥4.3.0, langgraph-sdk ≥0.4.6, langchain-core ≥1.4.7, which fix those packages' 7 IDs. Newest supporting 3.10 (D-087) |
| soupsieve | transitive | **≥4.0.0 when Python ≥3.11.5** | 3 IDs. Every fixed release needs Python ≥3.11.5, so the marker is `python_full_version >= "3.11.5"` (a `python_version >= "3.11"` marker would break installs on 3.11.0–3.11.4; found by the resolve check) |

Other files:

| File | Change |
| --- | --- |
| `.github/pip-audit-known.txt` | 50 IDs → 2: PYSEC-2022-252 (deep-translator, no fix, D-088) and PYSEC-2022-42974 (pre-existing; origin unrecorded, never reported for the WP-023 or WP-032 pin sets). Header records the Python 3.10 residuals |
| `.github/workflows/ci.yml` | Comment above the audit step updated; the step itself is unchanged |
| `tests/security/test_route_matrix.py` | Routes enumerated via FastAPI's public `iter_route_contexts()` when available, `app.routes` otherwise (see §C) |
| `tests/test_langgraph_pipeline_graph.py` | New, 5 tests: builds and runs the real monitor graph with stub nodes; nothing else in the suite touched langgraph |
| `tests/test_wp032_dependency_pins.py` | New, 4 tests: every fixed package stays at or above its fix; the soupsieve marker is exact; the Space has a fixed requests; no upgraded package is re-accepted in the list |

**Why "newest that supports Python 3.10":** CI's test matrix installs `requirements.txt` on 3.10,
3.11 and 3.12. The newest fastapi, starlette, langgraph, pymongo and soupsieve need 3.11. Keeping
3.10 means these versions; dropping 3.10 from the server matrix would allow newer ones. This is an
implementation choice inside the approved scope, not a recorded decision (open, §F).

## B. Acceptance

| Check | Result |
| --- | --- |
| Audit on the CI platform | **Measured.** pip-audit 2.10.1, 103 pinned packages (Linux, Python 3.11.5): **1 finding**, PYSEC-2022-252 (deep-translator, no fix). Before: 74 findings, 49 IDs, 12 packages |
| Installs on CI targets | **Measured.** Dry-run resolves (Linux, binary only) succeed for Python 3.10 and 3.11.5 with exactly the pinned versions; on 3.11.5 orjson is no longer in the tree |
| Test suite on the new pins | **Measured.** See §D |
| BL-0002 identical | **Measured.** 11/11 byte-identical on the unchanged eval env and with the upgraded packages (§D) |

## C. What broke, and the fix

FastAPI 0.162 no longer copies an included router's routes into `app.routes`; it keeps them
behind private `_IncludedRouter` wrappers. The security route matrix read `app.routes`, so under
the new FastAPI it saw only the 8 top-level routes and failed 2 tests (every `/api/v1/*` route
"missing"). The app itself is unaffected: no app code reads `app.routes`, and requests route as
before (the rest of the suite passes). The test now uses FastAPI's public `iter_route_contexts()`,
which yields each route's prefixed path, methods and effective dependency tree, and falls back to
`app.routes` on older FastAPI. Checked: no router declares router-level dependencies, so every
policy is on its route; the effective dependant still carries `require_tenant` etc. The matrix
(106 tests) passes on both FastAPI versions.

## D. Tests and eval

| Run | Result |
| --- | --- |
| Before (`8ab8672`, clean, default env, old pins) | 1,856 tests, 0 failed, 24 skipped |
| Upgraded venv, first run | 1,861 tests, 4 failed: 2 route matrix (real, §C), 2 timing (load, below) |
| Final, default env (old pins) | 1,861 tests, 0 failed, 24 skipped (collected before the 4 pin tests were added; those pass separately) |
| Final, upgraded venv | 1,865 tests, 1 failed, 24 skipped. The failure is the ReDoS timing case `many short turns` (6.2 s vs 3 s) |
| Timing failures | **Classified as machine load.** The same two timing tests (ReDoS case, auth p95 budget) failed on the **old** pins in the default env at the same time; the ReDoS case exercises only `fie/layers/many_shot.py`. Re-run alone: 14/14 pass, 3/3 runs, in both envs. Twelve `colab-mcp` server processes from other sessions were using CPU throughout (not stopped; not started here) |
| Mutation checks | PyJWT downgraded to 2.10.1 → caught; soupsieve marker loosened → caught; graph edge skipping `provenance_gate` → caught. Files restored; `engine/` unchanged |
| Ruff (CI flags) | Passes; new test files pass; `ci.yml` parses |
| Canonical eval (`failure-engine`, unchanged) | **Measured.** `canonical=True`; standard counts match; 11/11 per-prompt record files byte-identical to BL-0002. No measured path changed (requirements, tests and CI are not measured paths) |
| Eval with the upgraded packages | **Measured.** Same harness in a venv layered over `failure-engine` (Python 3.10.19, scikit-learn 1.7.2, xgboost 3.2.0, numpy 2.2.6 unchanged) with fastapi 0.162.5, starlette 1.7.0, PyJWT 2.15.1, pymongo 4.18.3, requests 2.34.2, python-dotenv 1.2.5, langgraph 1.2.25. Counts match; 11/11 record files byte-identical to BL-0002. The fingerprint records requests 2.34.2 (vs 2.32.5), confirming the venv was used; it is the only upgraded package the harness fingerprints. The harness reported `canonical=True` because the tree is clean and it does not gate on that package; this run is evidence, not a new baseline |

Environments: the default env is Python 3.13 and does **not** match `requirements.txt`
(scikit-learn 1.6.1, onnxruntime 1.24.4; the venv installs 1.7.2 and 1.23.2 over it). It also holds
other projects (langchain 0.3.30, langchain-groq, langchain-ollama, ariadx) that need
langchain-core <1.0, so it was deliberately not upgraded.

## E. Residual risk

- **Python 3.10 installs** keep orjson 3.13.0 (4 IDs, no fix) and soupsieve 2.10 (3 IDs; no fixed
  release supports 3.10). The CI audit runs on 3.11 and does not see them. Production images
  (`python:3.11-slim`) get the fixed versions. Recorded in the list header.
- **deep-translator** PYSEC-2022-252: no fix published; accepted (D-088).
- **pyproject.toml extras** were not changed: `[server]` floors (`fastapi>=0.100`,
  `pymongo>=4.6`, `langgraph>=0.2.0`, `python-dotenv>=1.0`) and `[fastapi]` (`starlette>=0.52.1`)
  still admit vulnerable versions for someone installing `fie-sdk[server]`. Raising them changes
  the published package; it belongs with the SDK release work.
- **sentry-sdk 2.45.0** and **uvicorn 0.34.0** were not upgraded (no findings); sentry's FastAPI
  integration was not exercised against FastAPI 0.162 (it is active only with `SENTRY_DSN`).

## F. Open

- Drop Python 3.10 from the server CI matrix to allow the newest fastapi/starlette/langgraph? (owner)
- PYSEC-2022-42974: remove once its origin is confirmed (owner).
- Raise the `pyproject.toml` `[server]` and `[fastapi]` floors (SDK release work).
- Gradio Space: the Space is a Gradio SDK Space; if it runs Python 3.10, soupsieve stays old there.
- First CI run on the new pins (all three matrix versions, the enforcing audit, the package job).
