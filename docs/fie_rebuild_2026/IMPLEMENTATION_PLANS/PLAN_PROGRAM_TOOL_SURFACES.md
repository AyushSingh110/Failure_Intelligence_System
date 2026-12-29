# Programme plan: FIE as a tool in four forms

| | |
|---|---|
| Status | **Proposed. Nothing in it is approved.** Each work package (WP) starts only after the owner approves it, one session per WP, one execution report each |
| Status update (2026-12-28) | **WP-021 Phase 4 approved and implemented** (committed `e67e141`; [EXECUTION_021_phase4-release-prep.md](../EXECUTION_REPORTS/EXECUTION_021_phase4-release-prep.md)). **D-076 approved.** |
| Status update (2026-12-28, later) | **WP-023 approved and implemented** (committed `8ab8672`; [EXECUTION_023_security-hotfix.md](../EXECUTION_REPORTS/EXECUTION_023_security-hotfix.md)). **D-078, D-082, D-083, D-086 approved** with the recommended answers. WP-032 (dependency upgrades) proposed. Every other WP and decision is still proposed |
| Status update (2026-12-28, WP-032) | **WP-032 (dependency upgrades) approved and implemented** (uncommitted; [EXECUTION_032_dependency-upgrades.md](../EXECUTION_REPORTS/EXECUTION_032_dependency-upgrades.md)). **D-087, D-088 approved.** Every other WP and decision is still proposed |
| Date | 2026-12-28 |
| Owner request | Ship FIE as a tool: Python SDK, hosted scan API, MCP server for AI agents, self-host image + CLI (all four chosen 2026-12-28) |
| Git at writing | `9487309` on `rebuild/wp-001-eval-harness`, clean |
| How it was made | Read-only ECC agents: `ecc:architect` (target design), `ecc:code-explorer` (surface inventory), `ecc:planner` (WP sequence). The main session checked the claims that change priority (§1.3) |
| Builds on | `ROADMAP.md` §3, §4, §5, §8, §9, §12; `PLAN_004_RUNTIME_POLICY.md`; `PLAN_021_PACKAGING_BASE_IMPORT.md` §7 |
| Decisions needed | D-069 to D-086, proposed in §5. None is recorded in the decision register until the owner answers |

---

## 1. Where FIE is today

### 1.1 The four surfaces

| Surface | Exists | Missing |
|---|---|---|
| **Python SDK** (`fie-sdk`, `import fie`) | `scan_prompt()` → `ScanResult` (schema 2, coverage, model identity); `fie.policy.decide()` with presets `compat@1`, `strict@1`, `review@1`; WP-021 packaging gates | No `Guard` or `Decision`. Policy applies only inside `preflight_check`, not to `scan_prompt` callers. Published 1.18.0 cannot be imported on a base install (fixed in the tree, unreleased). Network egress on by default |
| **Hosted API** (`app/`, HF Space) | WP-002 tenancy and auth; `/api/v1/monitor` runs the input guard inside the output monitor | **No `/v1/scan` route.** The guard inside `/monitor` fails open on a scanner exception (`app/routes/monitor.py:130-132`) and checks the quota after scanning. `FIEMiddleware` server mode posts to the missing route and fails open. The Gradio demo calls `scan_prompt` with no auth or rate limit (`deploy/huggingface/space_app.py:65`) |
| **MCP server** | Nothing | Everything |
| **Self-host** (Docker + CLI) | Root `Dockerfile` (whole server, built from source with `COPY . .`); `fie detect / explain / benchmark` | A scan-only image built from the gated wheel. CLI `--threshold` is parsed but never used (`fie/__main__.py:334` vs `:117`). `benchmark` loads `../data/*.py`, which the wheel does not contain. No `models fetch/verify` |

### 1.2 Structural problems that block all four

1. **The SDK imports server code at run time:** `fie/adversarial.py:199` (`engine.fie_config` thresholds), `:1795` and `:1925` (`engine.hard_positive_collector`), `fie/preflight.py:119`, `fie/feedback_store.py:99` (`storage.database`). No test enforces the boundary.
2. **Hosted verdicts can drift from the measured baseline.** `POST /admin/guard/config` (`app/routes/admin.py:44-70`) rewrites scan thresholds for every tenant at run time, and `_get_attack_threshold` reads them. No eval gate is involved.
3. **Global mutable state decides verdicts.** The feedback whitelist and known-attack sets (`fie/feedback_store.py`) short-circuit every tenant's scan before any layer runs. The local backend writes to `~/.fie`.
4. **Egress on by default:**
   - a telemetry ping at `import fie`;
   - Google Translate for some non-English prompts;
   - a ~90 MB encoder auto-download;
   - the Groq tiebreaker whenever `GROQ_API_KEY` is set, which is an LLM call in the request path.

   The README says there is no network call. On the Space, Workstream B needs that key, so the hosted input guard likely calls Groq too. That is unverified, and it would mean hosted verdicts differ from BL-0002, which was measured hermetic.
5. **Settings parsed at import** (`fie/adversarial.py`, `fie/preflight.py`; server `config.py` reads `.env`).
6. **Workstream B lives in the core namespace** (`monitor`, `scan_output`, `stream_guard` exported from `fie`).
7. **Duplicate detector copies** in `engine/agents/adversarial/*` and `fie/layers/*`. The 2026-12-28 ReDoS had to be fixed twice.
8. **Packaging:**
   - the `[server]` extra cannot run `app/`, because the wheel ships only `fie/`;
   - `[ml]` leaves scikit-learn unpinned although the pickles need 1.7.2;
   - `requires-python >=3.9`, but the session tracker needs 3.10;
   - `meta_clf.pkl` and the PAIR head are still pickles (D-008 pending).
9. `examples/` are stale: they import a non-existent `fie_sdk`.

### 1.3 Claims checked by the main session

| Claim | Result |
|---|---|
| Admin route rewrites thresholds globally at run time | **Confirmed** (`app/routes/admin.py:54-64`, `fie/adversarial.py:215-232`) |
| Gradio demo scans with no auth | **Confirmed** (`space_app.py:65`). Intentional public demo, but it has no length cap or rate limit |
| CORS defaults to `*` | **Partly wrong.** `config.cors_origins=["*"]` exists but is dead: the live list is explicit (`app/main.py:62-69`). Cleanup only |
| Stage 14 security fixes not committed | **Wrong now:** the owner committed them as `9487309` |
| `WP-022` is free for "tenant-safe state" | **Wrong:** `PLAN_021 §7` already names the hermetic-default package WP-022. Numbering fixed in §2 |

---

## 2. Target architecture

### 2.1 One core, one result contract, four thin adapters

```
fie/                       core: base install, offline by default
  _contract.py             Decision, Risk, Reason, Coverage, Provenance (stdlib only)
  options.py               FieOptions: every env/config read, once, at construction
  egress.py                registry of opt-in outbound features, reported in coverage/provenance
  adversarial.py, layers/  detector (internals unchanged); scan_prompt/ScanResult kept
  policy.py                depends on _contract only
  guard.py                 Guard(policy, options).scan(text) -> Decision
  remote.py                client for POST /v1/scan -> Decision  (not FIEClient: that is Workstream B)
  integrations/            openai, anthropic, fastapi -> Guard or remote
  cli/                     fie scan | explain | models fetch/verify | serve
  serve/     [serve]       stateless scan router: POST /v1/scan, /health, /ready
  mcp/       [mcp]         stdio MCP server
  experimental/            monitor, output_scanner, stream_guard (Workstream B, warn-only)
gateway (today app/)       hosted, multi-tenant: auth, tenants, quotas, audit; mounts fie.serve
research/                  engine/, hallucination monitor, jury (later, WP-011b)
```

### 2.2 Dependency rules, each enforced by a test

1. `_contract` imports only the stdlib; `policy` imports only `_contract`.
2. The detector never imports `policy`, `guard` or any adapter.
3. Adapters (`integrations`, `cli`, `serve`, `mcp`, `remote`) import only `fie.guard` and `fie._contract`, and load their optional dependencies lazily.
4. `fie` never imports `app`, `engine`, `storage` or `research`. Server behaviour (hot config, event sinks) is injected through `FieOptions`. A sink receives a hash, never text.
5. `research` may import `fie`; nothing imports `research`.
6. No module reads the environment at import.

### 2.3 The `Decision` (schema v1, final shape in WP-007, D-071)

```
schema_version   1
action           allow | review | block | error
risk             {score, category, zone}
reasons          [{code, detector, score, threshold}]
coverage         WP-003 form + egress states ("translation": "disabled", ...)
provenance       {fie, policy "compat@1"+digest, model digests, config hash, egress_used}
input            {kind, length}            (+ sha256 in local surfaces only, D-071)
legacy           {is_attack, attack_type, confidence}
```

`scan_prompt()` and `ScanResult.is_attack` keep working unchanged. Matched spans appear only with `include_evidence=True`, truncated and escaped.

### 2.4 MCP server design (WP-027)

- **Tools:** `fie_scan_prompt {text, source?: user|tool|retrieval}` and `fie_status`. Text only, never a URL, so there is no fetching and no SSRF. The output is the `Decision` plus a fixed-vocabulary summary ("block: detector_block; coverage full; policy review@1") that never echoes the input. Length is capped (over the cap → `action="error"`). There are no policy or threshold arguments; policy comes from server config.
- **Not in v1:** `fie_scan_document`. PAIR is validated on short prompts, and one padding sentence halves detection (D-007). A document tool before WP-009 would invite that evasion (D-084).
- **Local stdio mode (default):** in-process `Guard`, hermetic, models fetched beforehand with `fie models fetch`, and the server refuses to scan if they fail verification. **Remote mode** (WP-031) is opt-in, and `provenance.egress_used` says so.
- **Failure:** any exception, timeout or load failure → `action="error"`, never `allow`.
- **Never:** rewrite, redact or block content itself; call an LLM; write content to disk; expose labelling, thresholds, policy edits or the hallucination monitor. Tool descriptions state "allow ≠ safe".

---

## 3. Work-package sequence

**Gates for every WP:**
- Full suite green, with the count recorded before the change.
- `python -m evals baseline` exits 0, and the 11 BL-0002 record files are byte-identical (except WPs marked "changes detection").
- `verify-determinism --all` exits 0.
- `tests/security` green, including the route matrix.
- `git diff --stat` within scope.
- Execution report, master log and worklog report written.
- The assistant never commits.

### Phase 0: ship what exists (no detection change)

| WP | Goal | Key acceptance | Size | Decisions |
|---|---|---|---|---|
| **WP-021 Ph4**: release prep | A 1.19.0 that imports on a base install, carrying the tokenizers `<1.0` pin and the Stage 14 fixes; scikit-learn pinned in `[ml]`; changelog; version-exists check in `publish-pypi.yml` | `release_check` passes on the built wheel; BL-0002 byte-identical; no network. Publishing is the owner's action | S | D-076 |
| **WP-023**: security hotfix (server, deploy, CI only; no `fie/` detection files) | Request body caps; credential-keyed, proxy-aware rate limits; atomic quota **before** the scan in `/monitor`; `/monitor` guard fails closed; Gradio length cap and IP rate limit; CI actions pinned to SHAs; enforcing `pip-audit`; admin threshold writes refused; dead `cors_origins` removed | Tests: 413 on oversize bodies; spoofed `X-Forwarded-For` does not reset a limit; N+1 concurrent requests → exactly N scanned; scanner raise → blocked/503; admin threshold write refused. BL-0002 identical | M | D-078, D-082, D-083, D-086 |

### Phase 1: milestone "SDK 2.0 usable"

| WP | Goal | Key acceptance | Detection | Size | Decisions |
|---|---|---|---|---|---|
| **WP-011a**: import boundary | Test that fails on any new `fie`→`engine/app/storage` import; thresholds and hard-positive collection become injected hooks (SDK default static/no-op, server registers today's hooks at startup) | Allowlist down to `feedback_store` only (removed in WP-028); BL-0002 identical; server startup test shows the hooks registered | No | S | — |
| **WP-022**: hermetic default | `fie/egress.py`: telemetry, translation, tiebreaker and model download all off by default, each a named opt-in reported in `coverage`; tiebreaker only with an explicit flag, never because a key is present; deterministic language id | Socket guard with no env set → zero connections; harness without overrides → BL-0002 byte-identical; 3-pass determinism with 0 flips; online vs offline delta reported per prompt on the multilingual pilot | **Yes**, for online users | M | D-073, D-074 |
| **WP-007**: `Decision`, `Guard`, `FieOptions` | `fie/_contract.py`, `fie/options.py`, `fie/guard.py`; `Guard.scan()` = `scan_prompt` + `decide`; legacy mapping; a `guard` subject in the evals harness | Under `compat@1`: all 11 BL-0002 files byte-identical through `Guard`; `legacy.is_attack == ScanResult.is_attack` on all 2,016 records; no env read after construction; a scanner failure never yields `allow`; `scan_prompt` unchanged | No | L | D-070, D-071, D-072 |
| **WP-024**: no pickle in production (D-008) | PAIR head as plain weights; meta-classifier as XGBoost JSON if equivalent | Max probability difference ≤ 1e-6 on the full baseline; verdicts identical; no `joblib`/`pickle` load under `fie/`; a tampered file is refused | No | M | D-079 |
| **WP-025**: SDK surfaces on `Guard` | OpenAI, Anthropic, `FIEMiddleware` local mode and `@monitor` on `Guard`; `@monitor` argument binding fixed; one `on_error` setting | Forced scanner raise → every wrapper follows `on_error`; under `strict@1` with the classifier missing, nothing is forwarded | No | M | D-072 |
| **WP-026**: CLI v2 | `fie scan --json` (prints the Decision; exit code by action); `fie models fetch\|verify` (manifest digests); `--threshold` deprecated with a warning; `benchmark` fixed or moved out of the wheel | CLI Decision = SDK Decision on 200 prompts; `models verify` rejects a tampered file | No | M | D-074 |
| **WP-006**: claims and the 2.0 release check | README, SECURITY.md and pyproject claims generated from reports; Workstream B labelled experimental; clean-venv install on Python 3.10–3.12; Python floor raised | Claim check in CI passes; clean venv reaches JailbreakBench 130/134. **Milestone SDK 2.0.0** (owner publishes) | No | M | D-075, D-085 |

### Phase 2: milestone "MCP local release"

| WP | Goal | Key acceptance | Size | Decisions |
|---|---|---|---|---|
| **WP-027**: MCP stdio server | `fie/mcp/` under `[mcp]`, as in §2.4 | MCP Decision byte-identical to the SDK on the baseline sets; socket guard (zero connections); planted-string test (input never echoed); oversize input → `error`; failed model verification → refuses; local MCP client handshake recorded | M | D-080, D-084 |

MCP comes **before** the hosted work: local MCP needs neither tenancy nor hosting.

### Phase 3: milestone "hosted `/v1/scan` public"

| WP | Goal | Key acceptance | Size | Decisions |
|---|---|---|---|---|
| **WP-028**: tenant-safe shared state (D-009) | Per-tenant feedback lists; global `~/.fie` short-circuit off unless a store is passed; threshold hook out of the request path; scan cache and `session_id` namespaced per tenant | Tenant-isolation test per store; hosted verdicts equal `Guard` on the baseline sets. Precondition: the owner checks the live Mongo for threshold overrides | M | — |
| **WP-017**: credential hardening | Keys hashed at rest; rotation invalidates old keys and tokens; credential-keyed limits | No key recoverable from the database; rotation test | M | — |
| **WP-010**: `fie.serve` and `POST /v1/scan` | Stateless router under `[serve]`, mounted by the gateway; body caps; quota before the scan; route-matrix entry; middleware server mode pointed at it; hosted preset `strict@1`, fail closed, hermetic | HTTP Decision byte-identical to the SDK on the baseline sets; middleware blocks a known attack end to end; forced raise → closed | L | D-077 |
| **WP-031**: MCP remote mode | Opt-in; calls `/v1/scan` | Egress reported; key never logged | S | — |

### Phase 4: milestone "self-host image"

| WP | Goal | Key acceptance | Size | Decisions |
|---|---|---|---|---|
| **WP-029**: scan-only image and `fie serve` | Image built with `pip install fie-sdk[serve]==X` and hashes (no `COPY . .`); non-root; models pre-fetched and verified; SBOM; signing if approved | Image parity on the baseline sets; zero egress at runtime; no `app/`, `engine/` or data in the image | M | D-081 |
| **WP-030**: four-surface parity gate | One release gate | SDK, CLI, HTTP, MCP and the image give byte-identical Decisions on all baseline sets | S | — |

### Later (already in the roadmap)

- WP-015: quickstart for all four forms; replace the stale `examples/`.
- WP-016: audit events, one per Decision; local MCP logs nothing.
- WP-011b: move `engine/`, the monitor and the jury to `research/`; remove the duplicate detectors.
- WP-009: windowed long-input scoring (changes detection), then `fie_scan_document`.
- WP-008: script handling (changes detection).

Also still open from the 2026-12-28 security review and not yet placed:
- ONNX encoder digest check → WP-022/WP-026 (`models verify`).
- `stream_guard` covers only 400 chars → WP-018.
- ReDoS fuzz of the other layers → a test-only item. Suggested inside WP-023, or before WP-027 at the latest, since MCP exposes the scanner to agent-supplied text.

---

## 4. First package to approve

**WP-021 Phase 4 (release prep), size S, no detection change.**
- The published 1.18.0 cannot be imported on a base install.
- Its tokenizers pin is open, so a fresh `[ml]` install today may run without PAIR. That is inferred from the Stage 14 CI root cause and not reproduced, because reproducing it would mean downloading tokenizers 1.0.
- Every later package builds on a release line that works.

**Alternative:** if abuse of the live Space matters more, approve **WP-023** first. Pausing the Gradio demo is an immediate mitigation that needs no code.

---

## 5. Owner decisions needed (proposed; not yet recorded)

| D | Question | Recommendation |
|---|---|---|
| D-069 | WP numbering | Keep the unused roadmap numbers (007/009/010/011/015/016/017); hermetic default = WP-022 as `PLAN_021 §7` says; new packages from WP-023 |
| D-070 | Preset names | Keep the code names (`compat@1` reproduces today) and correct the roadmap's "strict = today". `Guard` defaults to `compat@1`; hosted and image use `strict@1`; MCP uses `review@1` |
| D-071 | Decision schema v1 | The §2.3 fields; `input.sha256` left out of hosted responses (short prompts can be dictionary-attacked) |
| D-072 | Default on scanner failure | `Guard` returns `error`; integrations default `on_error="block"` from 2.0 |
| D-073 | Egress | All off; named opt-ins; tiebreaker needs an explicit flag; telemetry opt-in |
| D-074 | Encoder delivery | Explicit `fie models fetch` verified against the manifest digest; never automatic |
| D-075 | Python floor | `>=3.10` from 2.0 |
| D-076 | Versions | 1.19.0 now (WP-021 Ph4); 2.0.0 at the SDK milestone |
| D-077 | Hosted configuration | `strict@1`, fail closed, hermetic, no translation |
| D-078 | `/monitor` input guard on exception | Fail closed |
| D-079 | Meta-classifier pickle too | Yes: XGBoost JSON under the same equivalence gate |
| D-080 | `[mcp]` depends on the official `mcp` package (needs download approval) | Yes, pinned |
| D-081 | Image signing and registry | GHCR + cosign keyless via GitHub OIDC, approved for that stage |
| D-082 | Admin threshold route | Writes disabled; shared thresholds change only by release |
| D-083 | CI supply chain | Actions pinned to SHAs; enforcing `pip-audit`; owner sets up PyPI trusted publishing |
| D-084 | `fie_scan_document` in MCP v1 | No, not until WP-009 is measured |
| D-085 | Workstream B in 2.0 | Importable, labelled experimental, never part of the Decision |
| D-086 | Gradio demo | Keep with caps (WP-023); retire once `/v1/scan` is public |

---

## 6. Risks and uncertainties

- **Live configuration unknown.** Whether the live Mongo holds threshold overrides, and whether the Space's guard process has `GROQ_API_KEY`. Both would mean hosted verdicts differ from BL-0002 today. The owner can check; the assistant cannot.
- **Skipped vs unreachable translation:** that "skipped" behaves exactly like "unreachable" (so BL-0002 stays identical in WP-022) is inferred, not tested.
- Whether the manifest already lists a digest for the downloaded ONNX encoder, and whether XGBoost JSON export reproduces the meta-classifier exactly, are both unverified.
- MCP field names (`outputSchema`, structured content) must be checked against the pinned `mcp` SDK at implementation.
- **Sizes are estimates;** past packages ran 2–3.5× over plan.
- **Breaking changes in 2.0** (`on_error="block"`, Python floor, egress off) need a changelog and a deprecation period for `--threshold`.
