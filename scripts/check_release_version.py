"""
Refuse to publish a version that PyPI already has (WP-021 Phase 4, PLAN_021 AC-21).

    python scripts/check_release_version.py [--tag v1.19.0] [--package fie-sdk]
    python scripts/check_release_version.py --dist dist      # after the build: file names carry the version

Reads the version from pyproject.toml and asks PyPI's JSON API whether that exact version exists:

    200            the version is published (or yanked) -> exit 1, naming the version
    404            not on PyPI                          -> exit 0
    anything else  could not be established              -> exit 2 (a failure to check is never a pass)

With --tag (the pushed git tag), the tag must be exactly "v" + the version, so a tag can never
publish a different version than the one it names.

With --dist, no network is used: the directory must hold exactly one wheel and one sdist, both
named for the version in pyproject.toml. This ties the uploaded files to the checked version.

A version deleted from PyPI answers 404 here, but PyPI still refuses to accept its file names
again; that case fails at upload, not silently.

Standard library only. It imports nothing from `fie`.
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parent.parent
PYPI_JSON = "https://pypi.org/pypi/{package}/{version}/json"
# PEP 508 project names and PEP 440 public versions, conservatively: nothing that could change
# the URL's path or host reaches the request.
_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?$")

EXIT_OK, EXIT_REFUSED, EXIT_UNKNOWN = 0, 1, 2

# fetch(url) -> HTTP status code. Raises OSError (including URLError) or http.client.HTTPException
# when no status was received.
Fetch = Callable[[str], int]


def read_version(pyproject: Path) -> str:
    text = pyproject.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover - exercised on 3.9/3.10 only
        m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
        if not m:
            raise ValueError(f"no version in {pyproject}")
        return m.group(1)
    return tomllib.loads(text)["project"]["version"]


def _http_status(url: str, timeout: float = 20.0) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "fie-release-check", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https URL
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


def check_unpublished(package: str, version: str, fetch: Fetch = _http_status) -> tuple[int, str]:
    if not _NAME_RE.match(package):
        return EXIT_UNKNOWN, f"refusing to query: {package!r} is not a valid project name"
    if not _VERSION_RE.match(version):
        return EXIT_UNKNOWN, f"refusing to query: {version!r} is not a public PEP 440 version"
    url = PYPI_JSON.format(package=package, version=version)
    try:
        status = fetch(url)
    except (OSError, http.client.HTTPException) as exc:
        return EXIT_UNKNOWN, f"could not establish whether {package} {version} is on PyPI: {type(exc).__name__}: {exc}"
    if status == 200:
        return EXIT_REFUSED, (f"{package} {version} is already on PyPI. Publishing it again is refused: "
                              f"bump the version in pyproject.toml and add a changelog entry.")
    if status == 404:
        return EXIT_OK, f"{package} {version} is not on PyPI yet"
    return EXIT_UNKNOWN, f"could not establish whether {package} {version} is on PyPI: HTTP {status} from {url}"


def check_tag(tag: str, version: str) -> tuple[int, str]:
    if tag == f"v{version}":
        return EXIT_OK, f"tag {tag} names version {version}"
    return EXIT_REFUSED, f"tag {tag!r} does not name the version in pyproject.toml ({version}); expected v{version}"


def check_dist(dist: Path, package: str, version: str) -> tuple[int, str]:
    if not dist.is_dir():
        return EXIT_UNKNOWN, f"{dist} is not a directory"
    files = sorted(p.name for p in dist.iterdir())
    stem = f"{package.replace('-', '_')}-{version}"
    wheels = [f for f in files if f.endswith(".whl")]
    sdists = [f for f in files if f.endswith(".tar.gz")]
    problems = []
    if len(files) != 2 or len(wheels) != 1 or len(sdists) != 1:
        problems.append(f"expected exactly one wheel and one sdist, found {files}")
    problems += [f"{f} is not named for {package} {version}" for f in wheels if not f.startswith(stem + "-")]
    problems += [f"{f} is not named {stem}.tar.gz" for f in sdists if f != stem + ".tar.gz"]
    if problems:
        return EXIT_REFUSED, "; ".join(problems)
    return EXIT_OK, f"dist holds exactly {files}, both for {package} {version}"


def main(argv: list[str] | None = None, fetch: Fetch = _http_status) -> int:
    ap = argparse.ArgumentParser(description="Refuse a version PyPI already has.")
    ap.add_argument("--package", default="fie-sdk")
    ap.add_argument("--pyproject", default=str(REPO / "pyproject.toml"))
    ap.add_argument("--tag", help="the pushed git tag; must be v<version>")
    ap.add_argument("--dist", help="check the built files instead of PyPI (no network)")
    args = ap.parse_args(argv)

    try:
        version = read_version(Path(args.pyproject))
    except (OSError, ValueError, KeyError) as exc:
        print(f"release-version: cannot read the version: {type(exc).__name__}: {exc}")
        return EXIT_UNKNOWN

    checks = []
    if args.tag is not None:
        checks.append(check_tag(args.tag, version))
    if args.dist is not None:
        checks.append(check_dist(Path(args.dist), args.package, version))
    else:
        checks.append(check_unpublished(args.package, version, fetch))

    code = EXIT_OK
    for result, message in checks:
        print(f"release-version: {'OK' if result == EXIT_OK else 'FAIL'}: {message}")
        code = max(code, result)
    print(json.dumps({"package": args.package, "version": version, "exit": code}))
    return code


if __name__ == "__main__":
    sys.exit(main())
