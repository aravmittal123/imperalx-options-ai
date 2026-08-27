"""The data-provider contract.

Everything upstream of the quant engines goes through this interface, so the
system can be run against synthetic fixtures in CI, against cached historical
data during research, and against Alpaca in paper trading — without a single
change to the regime, volatility, strategy, scoring or risk layers.

Point-in-time discipline (spec §19): every method takes an explicit ``asof``.
A provider must return **only** data that existed at ``asof``.  This is what
prevents look-ahead bias from leaking into a backtest; the fixture provider
enforces it by construction, and the Alpaca provider enforces it by refusing
future timestamps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Protocol, runtime_checkable

from imperalx.data.schemas import Bar, EventData, OptionChain, OptionContract, Quote
from imperalx.errors import DataUnavailableError


@runtime_checkable
class SupportsOptions(Protocol):
    """Marker protocol: not every data provider can serve option chains."""

    def get_option_chain(self, symbol: str, asof: datetime) -> OptionChain: ...


class DataProvider(ABC):
    """Abstract market-data source.

    Implementations must be safe to construct without network access; any
    connection work belongs in :meth:`health_check`.
    """

    name: str = "abstract"
    supports_options: bool = False

    # ---- underlying ----

    @abstractmethod
    def get_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: str = "1Day",
    ) -> list[Bar]:
        """Historical bars in ``[start, end]`` inclusive, ascending by time."""

    @abstractmethod
    def get_latest_quote(self, symbol: str, asof: datetime) -> Quote:
        """Most recent underlying quote at or before ``asof``."""

    @abstractmethod
    def get_underlying_price(self, symbol: str, asof: datetime) -> float:
        """Reference price at ``asof``. Raises rather than guessing."""

    # ---- options ----

    def get_option_chain(self, symbol: str, asof: datetime) -> OptionChain:
        """Full option chain visible at ``asof``."""
        raise DataUnavailableError(
            "provider does not supply option chains", provider=self.name, symbol=symbol
        )

    def price_contracts(self, occ_symbols: list[str], asof: datetime) -> dict[str, OptionContract]:
        """Quote specific contracts by OCC symbol at ``asof``.

        Distinct from :meth:`get_option_chain` and genuinely necessary: a chain
        is filtered to a strike band and a DTE window around *today*, but an
        open position's legs drift out of both as the underlying moves and time
        passes. Marking a position from the current chain therefore fails
        exactly when the position has moved the most — which is precisely when
        its mark matters. Real brokers expose a per-contract snapshot for this
        reason; so does every provider here.

        Contracts that genuinely cannot be priced are **omitted** from the
        result rather than defaulted, so the caller can tell the difference
        between "worth nothing" and "unknown".
        """
        raise DataUnavailableError("provider cannot price individual contracts", provider=self.name)

    # ---- events ----

    def get_events(self, symbol: str, asof: datetime, horizon_days: int = 30) -> list[EventData]:
        """Scheduled events in ``(asof, asof + horizon_days]``.

        Default is "no known events", which is the honest answer for a provider
        with no calendar rather than an empty-but-implied-complete result.
        """
        return []

    # ---- lifecycle ----

    def health_check(self) -> dict[str, object]:
        """Connectivity / capability report used by ``imperalx doctor``."""
        return {"provider": self.name, "status": "ok", "supports_options": self.supports_options}

    def close(self) -> None:
        """Release sockets, file handles or pools. Safe to call twice."""
        return

    def __enter__(self) -> DataProvider:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} name={self.name!r} options={self.supports_options}>"


def build_provider(config: object, secrets: object | None = None) -> DataProvider:
    """Factory: turn ``config.data.provider`` into a live provider instance.

    Imports are deferred so that a missing optional dependency (``alpaca-py``)
    only breaks the path that actually needs it.
    """
    from imperalx.config import AppConfig, Secrets  # local import: avoid cycle

    assert isinstance(config, AppConfig)
    kind = config.data.provider

    if kind == "fixture":
        from imperalx.data.historical import FixtureDataProvider

        return FixtureDataProvider(config)

    if kind == "alpaca":
        from imperalx.data.alpaca import AlpacaDataProvider

        sec = secrets if isinstance(secrets, Secrets) else Secrets()
        return AlpacaDataProvider(config, sec)

    raise DataUnavailableError(f"unknown data provider '{kind}'", provider=kind)


__all__ = ["DataProvider", "SupportsOptions", "build_provider"]
