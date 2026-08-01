"""Back-compat shim: FWER/FDR methods now live in the foundation package honest-inference.

Romano-Wolf stepdown / White Reality Check / Benjamini-Hochberg are defined once in
``honest_inference.multiple_testing`` (topology Move 2, layered-siblings family); this module forwards
them so ``honest_backtest.multiple_testing`` imports keep working.
"""
from __future__ import annotations

from honest_inference import benjamini_hochberg, reality_check, romano_wolf

__all__ = ["romano_wolf", "reality_check", "benjamini_hochberg"]
