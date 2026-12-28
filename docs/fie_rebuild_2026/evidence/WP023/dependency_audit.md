# WP-023 dependency audit (2026-12-28)

Tool: pip-audit 2.10.1, run once locally against `requirements.txt` (approved network use for this stage).
Resolve method: requirements resolved into a throwaway venv in the scratch directory without `langdetect` (sdist-only, fails `--only-binary`), then `langdetect==1.0.9` and `six==1.17.0` added to the pinned list by hand; audit run with `-r pinned.txt --no-deps`.

Result: 74 findings, 49 unique IDs, 12 packages.

| Package | Findings |
|---|---|
| pyjwt | 22 |
| starlette | 14 |
| orjson | 8 |
| langgraph-checkpoint | 6 |
| pymongo | 5 |
| requests | 4 |
| langchain-core | 3 |
| langgraph | 3 |
| langgraph-sdk | 3 |
| soupsieve | 3 |
| python-dotenv | 2 |
| deep-translator | 1 |

Each ID, with its package, version and fixed-in versions, is listed in `.github/pip-audit-known.txt` (plus pre-existing PYSEC-2022-42974).
CI now runs pip-audit enforcing, ignoring only that list; a new finding fails the build. Upgrades are proposed as WP-032. 43 of the 49 IDs have a fixed release; 6 have none listed (orjson PYSEC-2026-4403 to -4406, deep-translator PYSEC-2022-252, pyjwt PYSEC-2025-183).

Check with the list applied: `audit_known.log` exit 0.
