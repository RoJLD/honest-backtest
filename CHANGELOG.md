# Changelog

All notable changes to **honest-backtest** are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).
Part of the `honest-*` core family; the cross-repo dependency map lives in the Quant-lab repo's
`docs/PLATFORM.md`. (Dates are when each version's code landed; the first public GitHub tag was v0.3.0 on
2026-08-01, v0.4.0 on 2026-08-02.)

## [0.4.0] — 2026-08-01

### Changed
- Now **depends on the `honest-inference` foundation** (core-family "Move 2"): `resample` and
  `multiple_testing` became thin shims re-exporting from `honest_inference`, removing the vendored
  duplication so the bootstrap + FWER primitives live once. Pins `honest-inference @ v0.1.0`.

## [0.3.0] — 2026-07-15

### Added
- Reproducibility layer: run **manifest** + **data-drift gate** (SP3/SP4) — a backtest records the code/data
  provenance it was produced against, and a drift guard catches silent input changes.

## [0.2.0] — 2026-07-15

### Added
- **Walk-forward backtest harness** (`engine` + `metrics` + `walkforward`) and an end-to-end
  backtest → deflate worked example.

## [0.1.0] — 2026-07-13

Initial cut. Backtest-honesty stat-core extracted from the Quant-lab program.

### Added
- Deflated Sharpe (DSR) / PBO / PSR, Diebold-Mariano, and Romano-Wolf / White Reality Check /
  Benjamini-Hochberg — the "is this backtest real?" battery.

[0.4.0]: https://github.com/RoJLD/honest-backtest/releases/tag/v0.4.0
[0.3.0]: https://github.com/RoJLD/honest-backtest/releases/tag/v0.3.0
