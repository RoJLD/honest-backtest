"""Run-reproducibility manifest.

Captures everything needed to re-run a computation identically: git commit,
working-tree cleanliness, config hash, Python and key library versions, host,
timestamp and the resolved random seed — plus deterministic fingerprints of the
input DataFrames. An honest backtest is a reproducible one: pin the environment
with a manifest, pin the inputs with a fingerprint, and detect upstream drift.
"""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

DEFAULT_PACKAGES = (
    "honest_backtest",
    "numpy",
    "scipy",
    "pandas",
)


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return out.stdout.strip()


def git_info(repo_root: Path) -> dict[str, Any]:
    """Return commit SHA, branch, and dirty flag. All values may be ``None``."""
    sha = _git(["rev-parse", "HEAD"], repo_root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    status = _git(["status", "--porcelain"], repo_root)
    dirty = None if status is None else bool(status)
    return {"sha": sha, "branch": branch, "dirty": dirty}


def package_versions(packages: Iterable[str] = DEFAULT_PACKAGES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in packages:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def hash_config(config: dict[str, Any]) -> str:
    """Stable SHA-256 of a config dict (sorted keys, UTF-8)."""
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def data_fingerprint(
    df: Any,
    name: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fingerprint of a DataFrame for reproducibility tracking.

    Captures shape, column names, index range and a SHA-256 over the row
    hashes (via :func:`pandas.util.hash_pandas_object`, which includes the
    index). Two DataFrames produce the same fingerprint iff they have the
    same index, columns and values in the same order.

    The data itself is not stored.
    """
    import pandas as pd

    n_cols = int(df.shape[1]) if df.ndim == 2 else 0
    columns = list(map(str, getattr(df, "columns", [])))
    if df.empty:
        fp: dict[str, Any] = {
            "name": name,
            "n_rows": 0,
            "n_cols": n_cols,
            "columns": columns,
            "index_start": None,
            "index_end": None,
            "sha256": "empty",
        }
    else:
        row_hashes = pd.util.hash_pandas_object(df, index=True).values
        fp = {
            "name": name,
            "n_rows": int(len(df)),
            "n_cols": n_cols,
            "columns": columns,
            "index_start": str(df.index[0]),
            "index_end": str(df.index[-1]),
            "sha256": hashlib.sha256(row_hashes.tobytes()).hexdigest(),
        }
    if extra:
        fp["extra"] = extra
    return fp


def build_manifest(
    config: dict[str, Any],
    repo_root: Path,
    seed: int | None = None,
    data_fingerprints: dict[str, dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": seed if seed is not None else config.get("random_state"),
        "config_sha256": hash_config(config),
        "config": config,
        "git": git_info(repo_root),
        "packages": package_versions(),
    }
    if data_fingerprints:
        manifest["data_fingerprints"] = data_fingerprints
    if extra:
        manifest["extra"] = extra
    return manifest


def write_manifest(manifest: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path
