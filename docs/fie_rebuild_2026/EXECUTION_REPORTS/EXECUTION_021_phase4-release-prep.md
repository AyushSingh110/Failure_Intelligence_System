# EXECUTION_021, Phase 4 — version and release preparation for 1.19.0 (WP-021)

| | |
| --- | --- |
| Work package | WP-021 Phase 4 (PLAN_021 §6), approved by the owner on 2026-12-28 as the first package of `PLAN_PROGRAM_TOOL_SURFACES.md` |
| Status | **COMPLETE locally.** AC-21 and AC-22 implemented and tested offline; the publish workflow itself has not run (it runs only on a `v*` tag or by hand) |
| Commit status | **NOT COMMITTED.** Nothing staged, pushed, tagged, published or deployed |
| Date | 2026-12-28 |
| Branch / HEAD | `rebuild/wp-001-eval-harness` / `9487309` |
| Canonical baseline | `BL-0002_pair-v6.3b_fie-70de7053`, unchanged |
| Decision | D-076 (versions): 1.19.0 now, 2.0.0 at the SDK milestone |
| Evidence | `docs/fie_rebuild_2026/evidence/WP021/phase4/` |

Labels: **measured** (here, in the evidence), **inferred**.

---

## A. What changed

| File | Change |
| --- | --- |
| `pyproject.toml` | `version` 1.18.0 → **1.19.0**. `scikit-learn==1.7.2` in `[ml]` and `[all]` (was `>=1.3`), with a comment giving the reason |
| `scripts/check_release_version.py` | New. Refuses a version PyPI already has; a pushed tag must be `v<version>`; `--dist` checks that `dist/` holds exactly one wheel and one sdist named for the version. Standard library only |
| `.github/workflows/publish-pypi.yml` | (1) The version check runs before anything is built (AC-21). (2) After `twine check`: record the digests of `dist/*`, run `scripts/release_check.py` on the wheel (T-base, T-fastapi), upload the report, then re-check the digests with `sha256sum -c` immediately before the upload step (AC-22) |
| `.gitignore` | The three release scripts are listed as exceptions to `scripts/*`, so a new one cannot be left out of a commit (the PR #25 failure) |
| `tests/test_release_version.py` | New, 39 tests, no network (urlopen is made to fail) |
| `CHANGELOG.md` | `[1.19.0]` section: upgrade notes, packaging, detection, results/policy, security, what has not changed; the former `[Unreleased]` warn-only notes folded in |
| `README.md` | One paragraph: `[ml]` needs Python 3.10+ |

**Unchanged:** every file under `fie/`, `engine/`, `app/`, `storage/`, `evals/`; the models and
the manifest; `scripts/release_check.py`; `scripts/verify_package_artifacts.py`; `ci.yml`.
No detection code was touched.

## B. Why scikit-learn is pinned exactly

- The default classifier `pair_intent_classifier_v6_3b.pkl` records `_sklearn_version` 1.7.2.
  Read from the file's bytes; **no pickle was deserialized** (measured).
- BL-0002 was measured with scikit-learn 1.7.2 (its fingerprint).
- `requirements.txt` already pinned `scikit-learn==1.7.2`; `[ml]` allowed any `>=1.3`.
- **Consequence:** scikit-learn 1.7.2 declares `Requires-Python: >=3.10`, so `fie-sdk[ml]` and
  `fie-sdk[all]` cannot be installed on Python 3.9. The base install keeps `>=3.9`. Documented
  in the changelog and README. Raising `requires-python` is D-075 (proposed for 2.0).
- `meta_clf.pkl` is an XGBoost model; xgboost is not pinned (BL-0002 records are identical under
  xgboost 3.2.0 and 2.1.4, master log UQ-7).

## C. Acceptance criteria

| # | Criterion | Result |
| --- | --- | --- |
| AC-21 | Publish refuses a version PyPI already has, before building | **Implemented and tested offline.** 200 → exit 1 naming the version; 404 → 0; any other status, `OSError` or `http.client.HTTPException` → 2. Malformed names are never sent. Step order tested. The live PyPI query has **not** run (no network) |
| AC-22 | The gate runs on the exact uploaded file; its digest is logged | **Implemented and tested offline.** Digests recorded before the gate and checked again right before upload; `continue-on-error` absent; the publish step has no `if:` |
| AC-23 | Two builds of the same input are byte-identical | **Measured:** wheel built twice from the same sdist, and once more from the final tree: all `1ad5ef08…`; sdist `9853eed0…` both times |
| AC-15 | Archive content equals the manifest | **Measured:** `verify_package_artifacts.py` PASSED on the sdist and the wheel-from-sdist (16 approved artifacts plus the derived manifest) |
| AC-19 | Tree behaviour unchanged | **Measured:** full suite (§D); canonical eval before and after: counts match and all 11 record files byte-identical to BL-0002 |
| AC-1 to AC-12 on the 1.19.0 wheel | Installed-wheel gate | **Not run locally.** It needs dependency wheels from an index and no local wheelhouse exists. It runs in CI's `package` job on push, and in the publish workflow before upload |

Also measured: `twine check` PASSED for both files; `release_check.py --selftest` 49/49;
the wheel's metadata has `Version: 1.19.0`, `Requires-Python: >=3.9`, `scikit-learn==1.7.2` for
`ml` and `all`, `tokenizers<1.0,>=0.20`.

## D. Tests

| Run | Result |
| --- | --- |
| Before (`9487309`, clean) | 1,779 tests, 0 failed, 0 errors, 24 skipped |
| After (final tree) | 1,818 tests, 0 failed, 0 errors, 24 skipped (the 1,779 plus 39 new). The WP-004 tripwire passes: no detector path changed |
| New tests | 39 in `tests/test_release_version.py` |
| Mutation checks | Three deliberate defects, each caught by a named test: other HTTP statuses treated as a pass; the version check moved after the build; the `[ml]` pin loosened. Files restored and re-verified |
| Canonical eval, before | `canonical=True`; counts match; 11/11 record files byte-identical to BL-0002. This also shows the Stage 14 security fixes changed no record |
| Canonical eval, after | Counts match; 11/11 record files byte-identical. `canonical=False` **only** because `pyproject.toml` (a measured path) is uncommitted, which the harness refuses by design |

Environments: tests on the default Python 3.13 environment; eval and builds in `failure-engine`
(Python 3.10.19, scikit-learn 1.7.2, xgboost 3.2.0, the exact BL-0002 versions); builds with
`--no-isolation` and hatchling 1.29.0, `SOURCE_DATE_EPOCH=1700000000`.

## E. Review

An ECC code-reviewer agent reviewed the diff read-only. Findings and what was done:

| Severity | Finding | Action |
| --- | --- | --- |
| High | The changelog said `FIEMiddleware` scans "every text in a JSON body". Verified false: `system`, list-valued `input`/`prompt`, nested objects and `input_text` blocks are not scanned | Changelog narrowed to what is scanned and lists what is not. Extending the extractor changes the detection path and is **left open** (WP-025 or WP-023) |
| Low | `http.client.HTTPException` escaped the "could not establish" path (exit 1 with a traceback instead of 2) | Caught; tested with `BadStatusLine` and `IncompleteRead` |
| Low | Workflow tests missed `continue-on-error` and an `if:` on the publish step | Two assertions added |

I also tightened one thing myself: `--dist` required only a prefix for the sdist name; it must
now be exactly `fie_sdk-<version>.tar.gz`.

## F. Not done, and open

- **Publishing 1.19.0** is the owner's action: push a `v1.19.0` tag (or run the workflow by
  hand). The changelog heading then gets the release date, and the README sentence "the current
  PyPI release (1.18.0) predates the packaging fixes" should be updated.
- **Yanking 1.18.0** (W21-6) is the owner's call.
- **The PyPI `description`** in `pyproject.toml` repeats performance claims ("4.3x lower…",
  "multilingual 14/14 recall") that 1.19.0 would republish. Not changed here; it belongs to WP-006.
- **`FIEMiddleware` coverage gaps** (see §E).
- **The publish workflow still uses a token and unpinned action tags**; both are WP-023 scope.
- The installed-wheel gate on 1.19.0 runs first in CI after the owner commits.
