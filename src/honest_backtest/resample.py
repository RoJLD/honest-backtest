"""Back-compat shim: block-bootstrap resampling now lives in the foundation package honest-inference.

The logic is defined once in ``honest_inference.bootstrap`` (topology Move 2, layered-siblings family);
this module forwards the historical names so ``honest_backtest.resample`` imports keep working.
"""
from __future__ import annotations

from honest_inference import block_resample_index as block_resample_idx
from honest_inference import bootstrap_ci as ci_from_bootstrap

__all__ = ["block_resample_idx", "ci_from_bootstrap"]
