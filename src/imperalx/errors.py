"""Structured exception hierarchy.

Spec §34: *no silent failures*.  Every external call raises one of these, and
``except Exception: pass`` is banned by the contributing guide and by a ruff
rule.  Each error carries structured ``context`` so the audit log can record
*why* something failed without re-parsing message strings.
"""

from __future__ import annotations

from typing import Any


class ImperalXError(Exception):
    """Base class for every error raised by ImperalX."""

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = context

    def to_dict(self) -> dict[str, Any]:
        return {"error": type(self).__name__, "message": self.message, "context": self.context}

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        if not self.context:
            return self.message
        detail = ", ".join(f"{k}={v!r}" for k, v in self.context.items())
        return f"{self.message} ({detail})"


# ---- configuration & safety ------------------------------------------------


class ConfigurationError(ImperalXError):
    """Malformed, missing or internally inconsistent configuration."""


class UnsafeModeError(ImperalXError):
    """The process is not provably in paper/backtest mode. Always fatal."""


# ---- data ------------------------------------------------------------------


class DataError(ImperalXError):
    """Base class for data-layer failures."""


class DataUnavailableError(DataError):
    """The provider responded, but the requested data does not exist."""


class StaleDataError(DataError):
    """Data was returned but is older than the configured staleness bound."""


class ProviderAuthError(DataError):
    """Authentication with an upstream provider failed."""


class ProviderRateLimitError(DataError):
    """Upstream rate limit hit. Callers should back off, never silently drop."""


class ProviderTimeoutError(DataError):
    """Upstream call exceeded its timeout."""


class MalformedResponseError(DataError):
    """Upstream returned a payload that failed schema validation."""


# ---- options / quant -------------------------------------------------------


class OptionChainError(DataError):
    """No usable option chain for the requested symbol/expiration."""


class ContractNotFoundError(DataError):
    """A specific option contract could not be resolved."""


class InsufficientDataError(DataError):
    """Not enough history to compute a requested statistic."""


class CalculationError(ImperalXError):
    """A quantitative calculation could not converge or was given bad input."""


# ---- strategy / risk -------------------------------------------------------


class StrategyError(ImperalXError):
    """Base class for strategy-plugin failures."""


class StrategyRegistrationError(StrategyError):
    """A strategy plugin is missing, misconfigured, or duplicated."""


class RiskEngineError(ImperalXError):
    """The risk engine could not evaluate a candidate. Treated as a rejection."""


class RiskVetoError(ImperalXError):
    """Raised when something attempts to execute a trade the risk engine rejected."""


# ---- execution -------------------------------------------------------------


class ExecutionError(ImperalXError):
    """Base class for execution-layer failures."""


class OrderRejectedError(ExecutionError):
    """The broker rejected the order."""


class OrderTimeoutError(ExecutionError):
    """The order did not reach a terminal state within the poll timeout."""


class DuplicateOrderError(ExecutionError):
    """A client order id collided; the order may already exist."""


class ReconciliationError(ExecutionError):
    """Local position state disagrees with the broker."""


# ---- llm -------------------------------------------------------------------


class LLMError(ImperalXError):
    """Base class for LLM-layer failures."""


class LLMOutputError(LLMError):
    """The model returned output that failed schema validation or touched a
    forbidden field (see ``llm.forbidden_output_fields``)."""


__all__ = [name for name in dir() if name.endswith("Error")]
