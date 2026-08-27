"""ImperalX — regime-aware, risk-gated options research and paper-trading platform.

Pipeline:
    market data -> regime -> volatility -> option chain -> strategy candidates
    -> scoring -> RISK GATE (veto authority) -> execution -> P&L -> feedback

Paper trading only. See :mod:`imperalx.config.enforce_paper_mode`.
"""

from imperalx.errors import ImperalXError

__version__ = "0.1.0"
__all__ = ["ImperalXError", "__version__"]
