# WP-032 dependency audit (2026-12-28)

Tool: pip-audit 2.10.1, one run (approved for this stage), `-r pinned311.txt --no-deps`.
Pinned set (103 packages, Linux / Python 3.11.5, the CI audit platform): the upgraded server tree from today's dry-run resolve, plus the unchanged ML stack's dependency closure taken from the WP-023 resolve (computed from each package's declared requirements), plus langdetect 1.0.9 and six 1.17.0.

Result: 1 finding(s) in 103 audited packages.

| Package | Version | ID | Fix |
|---|---|---|---|
| deep-translator | 1.11.4 | PYSEC-2022-252 | none published |

Before WP-032 (WP-023 audit): 74 findings, 49 IDs, 12 packages.

Not seen by this audit: on Python 3.10, orjson 3.13.0 (4 IDs, no fix) and soupsieve 2.10 (3 IDs; fixed releases need Python >=3.11.5) remain. See `ci_target_resolve.json`.
