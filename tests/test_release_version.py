"""
tests/test_release_version.py — release hygiene (WP-021 Phase 4, PLAN_021 AC-21 and AC-22).

1. scripts/check_release_version.py refuses a version PyPI already has, refuses a tag that names
   another version, and never reads "could not check" as "not published". PyPI is never
   contacted here: every test injects the HTTP status, and urlopen is made to fail loudly.
2. publish-pypi.yml runs that check before anything is built, and runs the installed-wheel gate
   on the files it uploads, re-checking their digests just before the upload step.
3. scikit-learn is pinned to one version everywhere the shipped classifiers are installed.
"""
from __future__ import annotations

import http.client
import importlib.util
import re
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "check_release_version.py"
_spec = importlib.util.spec_from_file_location("check_release_version", SCRIPT)
assert _spec is not None and _spec.loader is not None
crv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crv)

PUBLISH = REPO / ".github" / "workflows" / "publish-pypi.yml"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("the test tried to reach the network")
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def status(code, seen=None):
    def fetch(url):
        if seen is not None:
            seen.append(url)
        return code
    return fetch


def pyproject(tmp_path, version="1.19.0"):
    p = tmp_path / "pyproject.toml"
    p.write_text(f'[project]\nname = "fie-sdk"\nversion = "{version}"\n', encoding="utf-8")
    return p


# ── 1. the version check ────────────────────────────────────────────────────

def test_a_published_version_is_refused_by_name():
    code, msg = crv.check_unpublished("fie-sdk", "1.18.0", status(200))
    assert code == crv.EXIT_REFUSED
    assert "1.18.0" in msg and "already on PyPI" in msg


def test_an_unpublished_version_passes_and_the_url_is_exact():
    seen = []
    code, _ = crv.check_unpublished("fie-sdk", "1.19.0", status(404, seen))
    assert code == crv.EXIT_OK
    assert seen == ["https://pypi.org/pypi/fie-sdk/1.19.0/json"]


@pytest.mark.parametrize("http", [301, 403, 429, 500, 503])
def test_any_other_answer_is_not_a_pass(http):
    code, msg = crv.check_unpublished("fie-sdk", "1.19.0", status(http))
    assert code == crv.EXIT_UNKNOWN and f"HTTP {http}" in msg


@pytest.mark.parametrize("exc", [OSError("network unreachable"), http.client.BadStatusLine("x"),
                                 http.client.IncompleteRead(b"")])
def test_no_answer_is_not_a_pass(exc):
    def offline(_url):
        raise exc
    code, msg = crv.check_unpublished("fie-sdk", "1.19.0", offline)
    assert code == crv.EXIT_UNKNOWN and "could not establish" in msg


@pytest.mark.parametrize("package,version", [
    ("fie-sdk/../evil", "1.19.0"), ("fie-sdk", "1.19.0/../../x"), ("fie sdk", "1.19.0"),
    ("fie-sdk", "1.19.0?x=1"), ("", "1.19.0"), ("fie-sdk", "v1.19.0"),
])
def test_malformed_names_are_never_sent(package, version):
    seen = []
    code, _ = crv.check_unpublished(package, version, status(404, seen))
    assert code == crv.EXIT_UNKNOWN and seen == []


@pytest.mark.parametrize("tag,ok", [("v1.19.0", True), ("1.19.0", False), ("v1.19.1", False),
                                    ("v1.19.0rc1", False), ("v1.19", False)])
def test_a_tag_must_name_exactly_the_version(tag, ok):
    code, _ = crv.check_tag(tag, "1.19.0")
    assert (code == crv.EXIT_OK) is ok


def _dist(tmp_path, names):
    d = tmp_path / "dist"
    d.mkdir()
    for n in names:
        (d / n).write_bytes(b"x")
    return d


def test_dist_with_the_versions_wheel_and_sdist_passes(tmp_path):
    d = _dist(tmp_path, ["fie_sdk-1.19.0-py3-none-any.whl", "fie_sdk-1.19.0.tar.gz"])
    assert crv.check_dist(d, "fie-sdk", "1.19.0")[0] == crv.EXIT_OK


@pytest.mark.parametrize("names", [
    ["fie_sdk-1.18.0-py3-none-any.whl", "fie_sdk-1.18.0.tar.gz"],
    ["fie_sdk-1.19.0-py3-none-any.whl", "fie_sdk-1.18.0.tar.gz"],
    ["fie_sdk-1.19.01-py3-none-any.whl", "fie_sdk-1.19.01.tar.gz"],
    ["fie_sdk-1.19.0-py3-none-any.whl"],
    ["fie_sdk-1.19.0-py3-none-any.whl", "fie_sdk-1.19.0.tar.gz", "extra.whl"],
    ["fie_sdk-1.19.0-py3-none-any.whl", "fie_sdk-1.19.0-py3-none-any.whl.bak"],
    ["fie_sdk-1.19.0-py3-none-any.whl", "fie_sdk-1.19.0-extra.tar.gz"],
])
def test_dist_with_anything_else_is_refused(tmp_path, names):
    d = _dist(tmp_path, names)
    assert crv.check_dist(d, "fie-sdk", "1.19.0")[0] == crv.EXIT_REFUSED


def test_main_reads_the_version_and_combines_the_tag_check(tmp_path, capsys):
    p = pyproject(tmp_path)
    assert crv.main(["--pyproject", str(p), "--tag", "v1.19.0"], fetch=status(404)) == crv.EXIT_OK
    assert crv.main(["--pyproject", str(p), "--tag", "v1.18.0"], fetch=status(404)) == crv.EXIT_REFUSED
    assert crv.main(["--pyproject", str(p)], fetch=status(200)) == crv.EXIT_REFUSED
    assert crv.main(["--pyproject", str(p)], fetch=status(500)) == crv.EXIT_UNKNOWN
    assert "1.19.0" in capsys.readouterr().out


def test_main_dist_mode_never_queries_pypi(tmp_path):
    p = pyproject(tmp_path)
    _dist(tmp_path, ["fie_sdk-1.19.0-py3-none-any.whl", "fie_sdk-1.19.0.tar.gz"])
    seen = []
    assert crv.main(["--pyproject", str(p), "--dist", str(tmp_path / "dist")], fetch=status(200, seen)) == 0
    assert seen == []


def test_an_unreadable_pyproject_is_not_a_pass(tmp_path):
    assert crv.main(["--pyproject", str(tmp_path / "missing.toml")], fetch=status(404)) == crv.EXIT_UNKNOWN


def test_the_repository_version_reads_the_same_way_the_sdk_reads_it():
    from fie.client import _resolve_sdk_version
    assert crv.read_version(REPO / "pyproject.toml") == _resolve_sdk_version()


def test_the_script_imports_nothing_from_fie():
    source = SCRIPT.read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+fie\b", source, re.MULTILINE)


# ── 2. the publish workflow ─────────────────────────────────────────────────

def _positions(text, *needles):
    out = []
    for n in needles:
        assert n in text, f"publish-pypi.yml no longer contains {n!r}"
        out.append(text.index(n))
    return out


def test_publish_refuses_an_existing_version_before_building():
    text = PUBLISH.read_text(encoding="utf-8")
    check, build = _positions(text, "python scripts/check_release_version.py", "python -m build --sdist")
    assert check < build
    # the tag is passed through the environment, never interpolated into the script
    assert 'args=(--tag "$REF_NAME")' in text and "${{ github.ref_name }}" in text
    assert "--tag ${{" not in text


def test_publish_gates_and_rechecks_the_exact_files_before_upload():
    text = PUBLISH.read_text(encoding="utf-8")
    record, gate, recheck, upload = _positions(
        text, 'sha256sum dist/* | tee "$RUNNER_TEMP/gated-SHA256SUMS.txt"',
        "python scripts/release_check.py", 'sha256sum -c "$RUNNER_TEMP/gated-SHA256SUMS.txt"',
        "pypa/gh-action-pypi-publish")
    assert record < gate < recheck < upload
    assert text.count("python scripts/check_release_version.py --dist dist") == 2
    # the archive gate still runs, before the installed-wheel gate
    assert text.index("python scripts/verify_package_artifacts.py --sdist") < gate


def test_no_step_can_be_skipped_past_or_ignored_on_the_way_to_upload():
    text = PUBLISH.read_text(encoding="utf-8")
    # a failing gate or re-check must stop the job ...
    assert "continue-on-error" not in text
    # ... and the upload step must not run on its own condition (e.g. `if: always()`)
    publish_step = text[text.index("- name: Publish to PyPI"):]
    assert "if:" not in publish_step


# ── 3. one scikit-learn version ─────────────────────────────────────────────

def _pins(text, name="scikit-learn"):
    return re.findall(rf'"?{re.escape(name)}\s*([=<>!~]=?[^",\s]*)"?', text)


def test_scikit_learn_is_pinned_to_one_version_everywhere():
    pyproject_text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    ml_m = re.search(r"^ml = \[(.*?)^\]", pyproject_text, re.MULTILINE | re.DOTALL)
    all_m = re.search(r"^all = \[(.*?)^\]", pyproject_text, re.MULTILINE | re.DOTALL)
    assert ml_m and all_m, "the [ml] and [all] extras are missing from pyproject.toml"
    ml, every = ml_m.group(1), all_m.group(1)
    req = (REPO / "requirements.txt").read_text(encoding="utf-8")
    req = "\n".join(line for line in req.splitlines() if not line.lstrip().startswith("#"))
    assert _pins(ml) == _pins(every) == _pins(req) == ["==1.7.2"]


def test_the_default_classifier_was_saved_with_the_pinned_version():
    # Read as bytes, never unpickled.
    pkl = REPO / "fie" / "models" / "pair_intent_classifier_v6_3b.pkl"
    if not pkl.exists():
        pytest.skip("model artifacts not downloaded (scripts/download_models.py)")
    data = pkl.read_bytes()
    found = {m.group(1).decode() for m in re.finditer(rb"_sklearn_version.{0,16}?(\d+\.\d+\.\d+)", data, re.DOTALL)}
    assert found == {"1.7.2"}
