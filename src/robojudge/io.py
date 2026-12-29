"""Shared IO helpers: hashing, git provenance, run directories, manifests.

Protocol invariant 3 (README): every run directory carries a manifest
(inputs, config hash, model pins, row counts); an artifact without a manifest
is not evidence.  Everything that writes a run directory in this package goes
through :func:`write_manifest`.

Freeze protection (protocol invariant 1).  *Every* command in this package
writes through :func:`staged_out_dir`, which

* refuses, without ``--force``, to write into any directory that already holds
  a manifest **or** any freeze artifact (``bt_scores*.csv``,
  ``bootstrap_draws.npz``) -- a *partial* freeze (artifacts but no manifest, e.g.
  from an interrupted run) is protected too, and the refusal does not depend on
  which subcommand is doing the writing; and
* builds the run directory out of the way in ``<out>.tmp`` and publishes it with
  a single :func:`os.rename`, so an interrupted run can never leave a
  half-written directory at ``<out>``.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

MANIFEST_NAME = "manifest.json"

#: glob patterns whose presence marks a directory as (possibly partial) frozen
#: evidence.  Writing into such a directory always requires ``--force``.
FREEZE_ARTIFACT_GLOBS = (MANIFEST_NAME, "bt_scores*.csv", "bootstrap_draws.npz")

#: suffix of the staging directory used to build a run directory atomically
STAGING_SUFFIX = ".tmp"

# repo root = .../robojudge (parents: io.py -> robojudge -> src -> repo)
REPO_ROOT = Path(__file__).resolve().parents[2]


def utc_now_iso() -> str:
    """UTC timestamp, ISO-8601, second resolution, explicit Z."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def corpus_digest(entries: Iterable[tuple[str, str]]) -> str:
    """Order-independent digest over ``(relpath, sha256)`` pairs.

    The digest is ``sha256`` over the sorted ``"<sha256>  <relpath>\\n"`` lines,
    i.e. exactly the digest of a canonical ``sha256sum`` listing.  This lets a
    manifest hash a 3,284-file input corpus with one value that a reader can
    re-derive from the per-file listing we also write out.
    """
    lines = sorted(f"{sha}  {rel}\n" for rel, sha in entries)
    return sha256_bytes("".join(lines).encode("utf-8"))


def git_sha(root: str | Path | None = None) -> str:
    """Current git sha of the package repo, suffixed ``-dirty`` if uncommitted."""
    root = Path(root) if root is not None else REPO_ROOT
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def protected_artifacts(out_dir: str | Path) -> list[str]:
    """Sorted names of freeze artifacts already present in ``out_dir``.

    Empty list == the directory is free to write (it may still hold unrelated
    files; only the patterns in :data:`FREEZE_ARTIFACT_GLOBS` are protected).
    """
    out = Path(out_dir)
    if not out.is_dir():
        return []
    found: set[str] = set()
    for pattern in FREEZE_ARTIFACT_GLOBS:
        found.update(p.name for p in out.glob(pattern) if p.is_file())
    return sorted(found)


def check_out_dir(out_dir: str | Path, *, force: bool = False) -> list[str]:
    """Refuse to clobber existing (possibly partial) frozen evidence.

    Applies to every command: ``parse``, ``rank`` and ``h3`` all go through
    this, so no subcommand can overwrite another one's freeze by being pointed
    at its directory.  Returns the artifact names that were found (for the
    manifest / the caller's log).
    """
    out = Path(out_dir)
    found = protected_artifacts(out)
    if not found or force:
        return found
    kind = ("existing freeze" if MANIFEST_NAME in found
            else f"PARTIAL freeze (freeze artifacts but no {MANIFEST_NAME})")
    raise FileExistsError(
        f"refusing to overwrite {kind} at {out} "
        f"(found: {', '.join(found)}); pass --force to overwrite"
    )


def staging_dir_for(out_dir: str | Path) -> Path:
    out = Path(out_dir)
    return out.parent / (out.name + STAGING_SUFFIX)


@contextlib.contextmanager
def staged_out_dir(out_dir: str | Path, *, force: bool = False) -> Iterator[Path]:
    """Build a run directory atomically.

    Checks the freeze guard, yields a fresh staging directory ``<out>.tmp`` for
    the caller to write into, and on clean exit publishes it to ``<out>`` with
    :func:`os.rename`.  On any exception the staging directory is removed and
    ``<out>`` is left exactly as it was: a run either produces a complete run
    directory or none at all.
    """
    out = Path(out_dir)
    check_out_dir(out, force=force)
    tmp = staging_dir_for(out)
    if tmp.exists():
        shutil.rmtree(tmp)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True)
    try:
        yield tmp
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if out.exists():
        replaced = out.parent / f"{out.name}.replaced-{_dt.datetime.now().strftime('%Y%m%dT%H%M%S%f')}"
        os.rename(out, replaced)
        try:
            os.rename(tmp, out)
        except BaseException:  # pragma: no cover - restore the original
            os.rename(replaced, out)
            raise
        shutil.rmtree(replaced, ignore_errors=True)
    else:
        os.rename(tmp, out)


def prepare_out_dir(out_dir: str | Path, *, force: bool = False) -> Path:
    """Freeze-guard ``out_dir`` and create it in place (no staging).

    Kept for callers that need a plain directory; everything that writes
    evidence uses :func:`staged_out_dir` instead.
    """
    out = Path(out_dir)
    check_out_dir(out, force=force)
    out.mkdir(parents=True, exist_ok=True)
    return out


def file_input(path: str | Path, *, root: str | Path | None = None) -> dict[str, Any]:
    """Manifest ``inputs`` entry for a single file."""
    p = Path(path)
    rel = str(p.resolve())
    if root is not None:
        try:
            rel = str(p.resolve().relative_to(Path(root).resolve()))
        except ValueError:
            pass
    return {"path": rel, "sha256": sha256_file(p)}


def write_manifest(
    out_dir: str | Path,
    *,
    inputs: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    row_counts: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``manifest.json`` into ``out_dir`` and return its path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "inputs": list(inputs),
        "config": dict(config),
        "git_sha": git_sha(),
        "created_at": utc_now_iso(),
        "row_counts": dict(row_counts),
    }
    if extra:
        manifest.update(dict(extra))
    path = out / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False,
                              default=_json_default) + "\n")
    return path


def _json_default(obj: Any) -> Any:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a hard dep
        raise TypeError(f"not JSON serialisable: {type(obj)!r}")
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")
