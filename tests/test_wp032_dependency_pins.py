"""Dependency pins stay at or above the releases that fix known vulnerabilities (WP-032).

pip-audit in CI catches a vulnerable version only on its own platform (Linux,
Python 3.11). These checks read the requirement files directly, so a downgrade
below a fixed release fails here on any platform, and no fixed package can be
quietly re-accepted in .github/pip-audit-known.txt.
"""
from __future__ import annotations

import re
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

REPO = Path(__file__).resolve().parents[1]

# Lowest release that carries every fix pip-audit reported on 2026-12-28.
FIXED_IN = {
    "starlette": "1.3.1",
    "pyjwt": "2.15.0",
    "pymongo": "4.18.3",
    "requests": "2.33.0",
    "python-dotenv": "1.2.2",
    "langgraph": "1.0.10",
    "soupsieve": "4.0.0",
}


def _requirements(path: Path) -> dict[str, Requirement]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        req = Requirement(line)
        out[req.name.lower()] = req
    return out


def _lowest_allowed(req: Requirement) -> Version:
    floors = [Version(s.version) for s in req.specifier if s.operator in ("==", ">=", "~=")]
    assert floors, f"{req} has no lower bound"
    return max(floors)


def test_every_fixed_package_is_pinned_at_or_above_its_fix():
    reqs = _requirements(REPO / "requirements.txt")
    for name, fixed in FIXED_IN.items():
        assert name in reqs, f"{name} is not declared in requirements.txt"
        assert _lowest_allowed(reqs[name]) >= Version(fixed), f"{reqs[name]} is below {fixed}"


def test_soupsieve_is_required_exactly_where_a_fixed_release_installs():
    # Every fixed soupsieve needs Python >= 3.11.5; a looser marker breaks 3.11.0-3.11.4.
    for path in (REPO / "requirements.txt", REPO / "deploy" / "huggingface" / "requirements-space.txt"):
        req = _requirements(path)["soupsieve"]
        assert str(req.marker) == 'python_full_version >= "3.11.5"', path


def test_the_space_installs_a_fixed_requests():
    req = _requirements(REPO / "deploy" / "huggingface" / "requirements-space.txt")["requests"]
    assert _lowest_allowed(req) >= Version(FIXED_IN["requests"])


def test_no_upgraded_package_is_re_accepted_in_the_audit_list():
    text = (REPO / ".github" / "pip-audit-known.txt").read_text(encoding="utf-8")
    named = {m.lower() for m in re.findall(r"#\s*([\w.-]+)==", text)}
    assert named.isdisjoint(FIXED_IN), named & set(FIXED_IN)
