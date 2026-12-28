# WP-023 GitHub Actions pins (2026-12-28)

Each tag was resolved to its commit with read-only `gh api repos/<owner>/<repo>/commits/<tag>` (approved network use for this stage). Every `uses:` line in both workflows now names a full 40-character SHA, with the tag as a comment.

| Action | SHA | Tag |
|---|---|---|
| actions/checkout | `11d5960a326750d5838078e36cf38b85af677262` | v4.4.0 |
| actions/setup-python | `a26af69be951a213d495a4c3e4e4022e16d87065` | v5.6.0 |
| actions/upload-artifact | `ea165f8d65b6e75b540449e92b4886f43607fa02` | v4.6.2 |
| codecov/codecov-action | `b9fd7d16f6d7d1b5d2bec1a2887e65ceed900238` | v4.6.0 |
| gitleaks/gitleaks-action | `ff98106e4c7b2bc287b24eaf42907196329070c7` | v2.3.9 |
| pypa/gh-action-pypi-publish | `7245906fb61fa33a13554f9d5fb856fe61758086` | v1.14.3 |

`uses:` lines: ci.yml 17, publish-pypi.yml 4; unpinned: 0.
