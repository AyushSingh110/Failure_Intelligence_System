"""Download FIE model artifacts from GitHub Release assets.

The trained model files (.pkl classifiers, FAISS index) are deliberately not
tracked in git — they are distributed as assets on a GitHub Release so that:

  1. A fresh `git clone` can be made fully functional with one command.
  2. CI-built Docker images and PyPI wheels contain the real models instead
     of silently falling back to rule-based detection.
  3. Every artifact is integrity-checked against a pinned SHA-256 before use.

Usage:
    python scripts/download_models.py            # download missing/changed files
    python scripts/download_models.py --check    # verify local files only, no network
    python scripts/download_models.py --strict   # exit 1 if the release is unreachable
    python scripts/download_models.py --tag models-v1.13.0   # override release tag

Exit codes:
    0  all artifacts present and verified (or release unavailable in non-strict mode)
    1  checksum mismatch (always fatal — never run with corrupt models), or
       release unreachable in --strict mode, or the package manifest could not
       be derived from the inventory

When every artifact in the inventory has been verified, this script also writes
`fie/models/MANIFEST.json`: the package's own manifest, derived from
`scripts/model_manifest.json` and from nothing else. It is a generated file — never
edit it, never commit it. It is not written by `--check`, and it is not written or
replaced when any artifact is missing, unreachable or corrupt, so it can never
describe an inventory that was only partly verified.

The release asset for a manifest entry `fie/models/foo.pkl` must be named
`fie__models__foo.pkl` (slashes become double underscores — release assets are
a flat namespace). See docs/OPERATIONS.md for the upload procedure.

Stdlib only — safe to run before `pip install -r requirements.txt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import ssl
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MANIFEST_PATH = os.path.join(HERE, "model_manifest.json")
# The derived manifest, and the one module that knows how to derive it.
PACKAGE_MANIFEST_REL = "fie/models/MANIFEST.json"
INTEGRITY_MODULE_PATH = os.path.join(ROOT, "fie", "_model_integrity.py")


def _load_manifest() -> dict:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _integrity():
    """
    fie/_model_integrity.py, loaded by file path.

    It needs only the standard library. `import fie` would pull in the SDK's dependencies,
    which are not installed when this script runs (see "Stdlib only" above).
    """
    import importlib.util

    name = "_fie_model_integrity"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, INTEGRITY_MODULE_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _write_package_manifest() -> str:
    """
    Derive fie/models/MANIFEST.json from the inventory and write it in one step.

    Call only after every artifact has been verified. The file is replaced atomically, so a
    reader never sees half of it, and a failure leaves whatever was there before.
    """
    with open(MANIFEST_PATH, "rb") as f:
        data = _integrity().derive_package_manifest(f.read())
    dest = os.path.join(ROOT, *PACKAGE_MANIFEST_REL.split("/"))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dest))
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return dest


def _asset_name(rel_path: str) -> str:
    # Release assets use the plain filename (no path prefix).
    return os.path.basename(rel_path)


# Transient failures get retried; permanent ones do not.
#
# A single SSL handshake blip on 1 of 25 assets failed an entire CI run with
# --strict. That is the classic flake that teaches a team to reflexively
# re-run CI, which is how genuine failures start getting ignored. Retrying
# transient network errors — and ONLY those — keeps a red build meaningful.
_MAX_ATTEMPTS = 3
_BACKOFF_BASE_S = 2.0


def _is_transient(exc: BaseException) -> bool:
    """
    True for errors worth retrying.

    A 404 means the asset is not published — retrying cannot fix that and
    would just slow the failure down. SSL handshakes, resets, timeouts and
    5xx are network weather.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500 or exc.code == 429
    return isinstance(exc, (ssl.SSLError, urllib.error.URLError, TimeoutError, ConnectionError, OSError))


def _download_once(url: str, dest: str, token: str = "") -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "fie-model-downloader"})
    if token:
        # Unredirected: release assets redirect to a CDN host, and urllib copies
        # ordinary headers onto the redirected request. The token is for GitHub
        # only and must not be sent on.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    # Write to a temp file first so an interrupted download never leaves a
    # half-written model where the runtime would try to load it.
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dest))
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, os.fdopen(fd, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _download(url: str, dest: str, token: str = "") -> None:
    """Download with bounded retries on transient network errors."""
    last: BaseException | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            _download_once(url, dest, token)
            return
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            last = exc
            if attempt == _MAX_ATTEMPTS or not _is_transient(exc):
                raise
            delay = _BACKOFF_BASE_S * (2 ** (attempt - 1))
            print(f"          attempt {attempt}/{_MAX_ATTEMPTS} failed "
                  f"({type(exc).__name__}); retrying in {delay:.0f}s")
            time.sleep(delay)
    if last is not None:
        raise last


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="verify local files against the manifest; no network access")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 when the release or an asset is unreachable "
                             "(default: warn and continue, so builds without the "
                             "release published yet are not broken)")
    parser.add_argument("--tag", default=os.getenv("FIE_MODELS_RELEASE", ""),
                        help="release tag to download from (default: manifest release_tag, "
                             "override via FIE_MODELS_RELEASE env var)")
    args = parser.parse_args()

    manifest = _load_manifest()
    repo = manifest["repo"]
    tag = args.tag or manifest["release_tag"]
    token = os.getenv("GITHUB_TOKEN", "")
    base_url = f"https://github.com/{repo}/releases/download/{tag}"

    ok, missing, mismatched, unreachable = [], [], [], []

    for art in manifest["artifacts"]:
        rel = art["path"]
        local = os.path.join(ROOT, rel.replace("/", os.sep))

        if os.path.exists(local) and _sha256(local) == art["sha256"]:
            ok.append(rel)
            continue

        if os.path.exists(local):
            print(f"[stale]   {rel} — checksum differs from manifest")
        else:
            print(f"[missing] {rel}")

        if args.check:
            missing.append(rel)
            continue

        url = f"{base_url}/{_asset_name(rel)}"
        try:
            print(f"          downloading {url}")
            _download(url, local, token)
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
            print(f"[warn]    could not download {rel}: {exc}")
            unreachable.append(rel)
            continue

        actual = _sha256(local)
        if actual != art["sha256"]:
            # A bad checksum after a successful download means the published
            # asset does not match the manifest — never trust that file.
            os.unlink(local)
            print(f"[FATAL]   {rel}: downloaded file sha256={actual[:16]}… "
                  f"does not match manifest {art['sha256'][:16]}… — deleted")
            mismatched.append(rel)
            continue
        ok.append(rel)
        print(f"[ok]      {rel} verified")

    total = len(manifest["artifacts"])
    print(f"\nverified {len(ok)}/{total} artifacts "
          f"({len(missing)} missing, {len(unreachable)} unreachable, {len(mismatched)} corrupt)")

    if mismatched:
        return 1
    if args.check and missing:
        return 1
    if unreachable:
        if args.strict:
            return 1
        print("[warn]    some artifacts unavailable — the system will run with "
              "rule-based fallbacks for those layers. Publish the release "
              f"'{tag}' (see docs/OPERATIONS.md) to enable full detection.")
        return 0

    # Every artifact in the inventory is present and verified. Only now is the package
    # manifest written; --check stays read-only.
    if not args.check:
        try:
            _write_package_manifest()
        except Exception as exc:  # noqa: BLE001 - only the expected kinds are reported; others re-raise
            # An inventory that breaks the rules, or a file that cannot be read or written.
            # The integrity module's own error class is matched by name because the module is
            # loaded by path and may itself be what failed to load.
            expected = isinstance(exc, (OSError, ValueError)) or any(
                cls.__name__ == "ModelIntegrityError" for cls in type(exc).__mro__)
            if not expected:
                raise
            print(f"[FATAL]   could not derive {PACKAGE_MANIFEST_REL} from the inventory: "
                  f"{type(exc).__name__}: {exc}")
            return 1
        print(f"[ok]      wrote {PACKAGE_MANIFEST_REL} (derived from scripts/model_manifest.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
