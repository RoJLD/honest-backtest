"""Detect upstream data drift by comparing fresh fingerprints to a stored reference.

The gate is data-source agnostic: you supply a ``fetcher`` (any callable
``(symbol, timeframe, start, end) -> DataFrame``) and a reference JSON of
expected fingerprints. ``run_drift_check`` re-fetches each target, fingerprints
it (see :func:`honest_backtest.manifest.data_fingerprint`), and returns exit
code 1 if any target drifted (or is missing its reference), 0 otherwise.

Usage::

    from honest_backtest import run_drift_check, synthetic_fetcher

    # Seed (or re-seed) the reference from the live source:
    run_drift_check("reference_fingerprints.json", fetcher=my_fetcher, seed=True)

    # Compare current data against the stored reference (CI / pre-deadline):
    rc = run_drift_check("reference_fingerprints.json", fetcher=my_fetcher)
    # rc == 0 -> no drift, rc == 1 -> drift detected (or a target missing)

The reference file has the shape::

    {
      "targets": {
        "btc_usdt_1h_2024Q1": {
          "symbol": "BTC/USDT", "timeframe": "1h",
          "start": "2024-01-01T00:00:00Z", "end": "2024-04-01T00:00:00Z",
          "expected_fingerprint": { "sha256": "...", "n_rows": 2160, ... }
        }
      }
    }

To add a new target: append the entry without ``expected_fingerprint``, then
run with ``seed=True`` to populate it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from honest_backtest.manifest import data_fingerprint

Fetcher = Callable[[str, str, str, str], pd.DataFrame]

SYNTHETIC_PREFIX = "synthetic:"


def _make_synthetic(seed: int, n: int = 100) -> pd.DataFrame:
    """Deterministic OHLCV-shaped frame for sentinel drift checks.

    Output is a function of ``seed`` only — independent of network, disk or
    system clock. If the fingerprint of a synthetic target ever changes, the
    bug is in *your* code (data_fingerprint, hash_pandas_object behaviour, a
    dependency upgrade), not in upstream data.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": rng.random(n),
            "high": rng.random(n),
            "low": rng.random(n),
            "close": rng.random(n),
            "volume": rng.random(n),
        },
        index=idx,
    )


def synthetic_fetcher(symbol: str, timeframe: str, start: str, end: str) -> pd.DataFrame:
    """A ready-made :data:`Fetcher` that returns deterministic synthetic OHLCV.

    Dispatches on ``symbol``: ``"synthetic:<seed>"`` yields the frame from
    :func:`_make_synthetic` for that seed. Lets you exercise the drift gate
    end-to-end without any network or real data (self-test / examples / CI).
    """
    if symbol.startswith(SYNTHETIC_PREFIX):
        seed = int(symbol[len(SYNTHETIC_PREFIX) :])
        return _make_synthetic(seed)
    raise ValueError(
        f"synthetic_fetcher only handles 'synthetic:<seed>' symbols, got {symbol!r} — "
        "supply your own Fetcher for real data sources."
    )


def _load_reference(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"targets": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_reference(path: Path, ref: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ref, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_drift_check(
    reference_path: Path,
    fetcher: Fetcher,
    seed: bool = False,
    out: Any = sys.stdout,
) -> int:
    """Compare or seed reference fingerprints. Returns 0 on success, 1 on drift."""
    reference_path = Path(reference_path)
    ref = _load_reference(reference_path)
    targets: dict[str, dict[str, Any]] = ref.get("targets") or {}

    if not targets:
        print(
            f"No drift targets defined in {reference_path}. "
            f"Edit the file to add entries, then re-run with seed=True.",
            file=out,
        )
        return 0

    if seed:
        for key, t in targets.items():
            df = fetcher(t["symbol"], t["timeframe"], t["start"], t["end"])
            t["expected_fingerprint"] = data_fingerprint(df, name=key)
        ref["targets"] = targets
        _save_reference(reference_path, ref)
        print(f"Seeded {len(targets)} reference fingerprint(s) -> {reference_path}", file=out)
        return 0

    drifted: list[str] = []
    for key, t in targets.items():
        df = fetcher(t["symbol"], t["timeframe"], t["start"], t["end"])
        current = data_fingerprint(df, name=key)
        expected = t.get("expected_fingerprint") or {}

        if not expected.get("sha256"):
            drifted.append(key)
            print(f"MISSING {key}  (no expected_fingerprint; run with seed=True)", file=out)
            continue

        if current["sha256"] != expected["sha256"]:
            drifted.append(key)
            print(f"DRIFT   {key}", file=out)
            print(
                f"  expected sha256={expected.get('sha256')}  n_rows={expected.get('n_rows')}",
                file=out,
            )
            print(f"  current  sha256={current['sha256']}  n_rows={current['n_rows']}", file=out)
        else:
            print(
                f"OK      {key}  sha256={current['sha256'][:12]}...  n_rows={current['n_rows']}",
                file=out,
            )

    return 1 if drifted else 0
