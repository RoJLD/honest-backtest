"""Tests for honest_backtest.manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from honest_backtest import manifest as M


def _ohlcv(start: str, n: int, freq: str = "1h") -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "open": range(n),
            "high": range(n),
            "low": range(n),
            "close": range(n),
            "volume": range(n),
        },
        index=idx,
    )


def test_hash_config_is_stable_under_key_reorder():
    a = {"x": 1, "y": [1, 2, 3]}
    b = {"y": [1, 2, 3], "x": 1}
    assert M.hash_config(a) == M.hash_config(b)


def test_hash_config_changes_with_value():
    a = {"seed": 42}
    b = {"seed": 43}
    assert M.hash_config(a) != M.hash_config(b)


def test_package_versions_returns_known_and_unknown():
    out = M.package_versions(["honest_backtest", "this_package_does_not_exist_xyz"])
    assert out["honest_backtest"] is not None
    assert out["this_package_does_not_exist_xyz"] is None


def test_build_manifest_carries_seed_and_hash(tmp_path: Path):
    cfg = {"random_state": 7, "markets": {"symbols": ["BTC/USDT"]}}
    man = M.build_manifest(cfg, repo_root=tmp_path, seed=None)
    assert man["seed"] == 7
    assert man["config_sha256"] == M.hash_config(cfg)
    assert "git" in man and set(man["git"]) == {"sha", "branch", "dirty"}
    assert man["packages"]["honest_backtest"]


def test_write_manifest_creates_parent_and_valid_json(tmp_path: Path):
    cfg = {"random_state": 1}
    man = M.build_manifest(cfg, repo_root=tmp_path)
    out = tmp_path / "results" / "manifest.json"
    M.write_manifest(man, out)
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["config_sha256"] == man["config_sha256"]


def test_data_fingerprint_stable_for_identical_frames():
    df1 = _ohlcv("2024-01-01", 10)
    df2 = _ohlcv("2024-01-01", 10)
    assert M.data_fingerprint(df1) == M.data_fingerprint(df2)


def test_data_fingerprint_changes_when_values_change():
    df1 = _ohlcv("2024-01-01", 10)
    df2 = df1.copy()
    df2.iloc[5, df2.columns.get_loc("close")] = 999
    assert M.data_fingerprint(df1)["sha256"] != M.data_fingerprint(df2)["sha256"]


def test_data_fingerprint_changes_when_index_changes():
    df1 = _ohlcv("2024-01-01", 10)
    df2 = _ohlcv("2024-02-01", 10)  # same values, different timestamps
    assert M.data_fingerprint(df1)["sha256"] != M.data_fingerprint(df2)["sha256"]
    assert M.data_fingerprint(df1)["index_start"] != M.data_fingerprint(df2)["index_start"]


def test_data_fingerprint_handles_empty_frame():
    empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    fp = M.data_fingerprint(empty, name="binance:BTC/USDT:1h")
    assert fp["n_rows"] == 0
    assert fp["sha256"] == "empty"
    assert fp["index_start"] is None
    assert fp["name"] == "binance:BTC/USDT:1h"


def test_data_fingerprint_carries_metadata():
    df = _ohlcv("2024-01-01", 5)
    fp = M.data_fingerprint(df, name="btc", extra={"source": "binance", "timeframe": "1h"})
    assert fp["name"] == "btc"
    assert fp["n_rows"] == 5
    assert fp["n_cols"] == 5
    assert fp["columns"] == ["open", "high", "low", "close", "volume"]
    assert fp["extra"] == {"source": "binance", "timeframe": "1h"}


def test_build_manifest_includes_data_fingerprints(tmp_path: Path):
    df = _ohlcv("2024-01-01", 10)
    fps = {"btc_1h": M.data_fingerprint(df, name="btc_1h")}
    man = M.build_manifest({"random_state": 1}, repo_root=tmp_path, data_fingerprints=fps)
    assert "data_fingerprints" in man
    assert man["data_fingerprints"]["btc_1h"]["n_rows"] == 10
