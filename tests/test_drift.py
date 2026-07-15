"""Tests for the data-drift gate.

Network is never hit: we inject a stub fetcher that returns prebuilt frames,
or use the bundled deterministic ``synthetic_fetcher``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from honest_backtest.drift import _make_synthetic, run_drift_check, synthetic_fetcher
from honest_backtest.manifest import data_fingerprint


def _ohlcv(start: str, n: int) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"close": range(n)}, index=idx)


def _make_fetcher(canned: pd.DataFrame):
    def _f(symbol: str, timeframe: str, start: str, end: str) -> pd.DataFrame:
        return canned

    return _f


def test_returns_zero_when_no_targets(tmp_path: Path):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"targets": {}}), encoding="utf-8")
    out = io.StringIO()
    rc = run_drift_check(reference_path=ref, fetcher=_make_fetcher(_ohlcv("2024-01-01", 1)), out=out)
    assert rc == 0
    assert "No drift targets" in out.getvalue()


def test_returns_zero_when_reference_file_missing(tmp_path: Path):
    rc = run_drift_check(
        reference_path=tmp_path / "does_not_exist.json",
        fetcher=_make_fetcher(_ohlcv("2024-01-01", 1)),
        out=io.StringIO(),
    )
    assert rc == 0


def test_accepts_str_reference_path(tmp_path: Path):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"targets": {}}), encoding="utf-8")
    rc = run_drift_check(
        reference_path=str(ref),  # str, not Path
        fetcher=_make_fetcher(_ohlcv("2024-01-01", 1)),
        out=io.StringIO(),
    )
    assert rc == 0


def test_seed_populates_expected_fingerprint(tmp_path: Path):
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(
        json.dumps(
            {
                "targets": {
                    "btc_2024Q1": {
                        "symbol": "BTC/USDT",
                        "timeframe": "1h",
                        "start": "2024-01-01T00:00:00Z",
                        "end": "2024-01-08T00:00:00Z",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    df = _ohlcv("2024-01-01", 168)
    rc = run_drift_check(reference_path=ref_path, fetcher=_make_fetcher(df), seed=True, out=io.StringIO())
    assert rc == 0
    seeded = json.loads(ref_path.read_text(encoding="utf-8"))
    fp = seeded["targets"]["btc_2024Q1"]["expected_fingerprint"]
    assert fp == data_fingerprint(df, name="btc_2024Q1")


def test_check_passes_when_fingerprint_matches(tmp_path: Path):
    ref_path = tmp_path / "ref.json"
    df = _ohlcv("2024-01-01", 100)
    expected_fp = data_fingerprint(df, name="btc_2024Q1")
    ref_path.write_text(
        json.dumps(
            {
                "targets": {
                    "btc_2024Q1": {
                        "symbol": "BTC/USDT",
                        "timeframe": "1h",
                        "start": "2024-01-01T00:00:00Z",
                        "end": "2024-01-05T03:00:00Z",
                        "expected_fingerprint": expected_fp,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    out = io.StringIO()
    rc = run_drift_check(reference_path=ref_path, fetcher=_make_fetcher(df), out=out)
    assert rc == 0
    assert "OK" in out.getvalue()


def test_check_fails_when_fingerprint_differs(tmp_path: Path):
    ref_path = tmp_path / "ref.json"
    original = _ohlcv("2024-01-01", 100)
    amended = original.copy()
    amended.iloc[10, 0] = 9999  # the source "amended" the data
    expected_fp = data_fingerprint(original, name="btc_2024Q1")
    ref_path.write_text(
        json.dumps(
            {
                "targets": {
                    "btc_2024Q1": {
                        "symbol": "BTC/USDT",
                        "timeframe": "1h",
                        "start": "2024-01-01T00:00:00Z",
                        "end": "2024-01-05T03:00:00Z",
                        "expected_fingerprint": expected_fp,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    out = io.StringIO()
    rc = run_drift_check(reference_path=ref_path, fetcher=_make_fetcher(amended), out=out)
    assert rc == 1
    msg = out.getvalue()
    assert "DRIFT" in msg
    assert expected_fp["sha256"] in msg


def test_make_synthetic_is_deterministic():
    a = _make_synthetic(42)
    b = _make_synthetic(42)
    assert data_fingerprint(a)["sha256"] == data_fingerprint(b)["sha256"]


def test_make_synthetic_changes_with_seed():
    assert (
        data_fingerprint(_make_synthetic(1))["sha256"]
        != data_fingerprint(_make_synthetic(2))["sha256"]
    )


def test_synthetic_fetcher_dispatches_without_network():
    """The bundled fetcher yields deterministic OHLCV for a synthetic: symbol, no network."""
    df = synthetic_fetcher("synthetic:42", "1h", "ignored", "ignored")
    assert len(df) == 100
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert data_fingerprint(df)["sha256"] == data_fingerprint(_make_synthetic(42))["sha256"]


def test_synthetic_fetcher_rejects_non_synthetic_symbol():
    import pytest

    with pytest.raises(ValueError, match="synthetic:"):
        synthetic_fetcher("BTC/USDT", "1h", "s", "e")


def test_check_flags_target_missing_expected_fingerprint(tmp_path: Path):
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(
        json.dumps(
            {
                "targets": {
                    "btc_2024Q1": {
                        "symbol": "BTC/USDT",
                        "timeframe": "1h",
                        "start": "2024-01-01T00:00:00Z",
                        "end": "2024-01-05T03:00:00Z",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    out = io.StringIO()
    rc = run_drift_check(
        reference_path=ref_path,
        fetcher=_make_fetcher(_ohlcv("2024-01-01", 100)),
        out=out,
    )
    assert rc == 1
    assert "MISSING" in out.getvalue()
