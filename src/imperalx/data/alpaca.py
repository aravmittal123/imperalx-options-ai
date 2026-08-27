"""Alpaca-backed market data provider.

Uses ``alpaca-py``.  The SDK import is deferred to construction time so that the
rest of ImperalX — quant engines, backtester, risk engine, tests — imports and
runs with no broker dependency installed at all.

Every upstream call is wrapped by :meth:`_call`, which maps SDK and HTTP errors
onto the structured hierarchy in :mod:`imperalx.errors`.  There is no
``except Exception: pass`` anywhere in this file, and a failed fetch never
degrades into a silently empty result (spec §34).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any, TypeVar

from imperalx.config import AppConfig, Secrets, enforce_paper_mode
from imperalx.data.base import DataProvider
from imperalx.data.cache import DiskCache, stable_key
from imperalx.data.schemas import (
    Bar,
    EventData,
    Greeks,
    OptionChain,
    OptionContract,
    OptionRight,
    Quote,
)
from imperalx.errors import (
    ConfigurationError,
    DataUnavailableError,
    MalformedResponseError,
    OptionChainError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    StaleDataError,
)
from imperalx.logging import get_logger

log = get_logger("data.alpaca")
T = TypeVar("T")

_TIMEFRAME_MAP = {
    "1Min": (1, "Min"),
    "5Min": (5, "Min"),
    "15Min": (15, "Min"),
    "1Hour": (1, "Hour"),
    "1Day": (1, "Day"),
}


class AlpacaDataProvider(DataProvider):
    """Market data from Alpaca's stock and options data APIs."""

    name = "alpaca"
    supports_options = True

    def __init__(self, config: AppConfig, secrets: Secrets | None = None) -> None:
        self.config = config
        self.secrets = secrets or Secrets()
        enforce_paper_mode(config, self.secrets)

        if not self.secrets.has_alpaca:
            raise ProviderAuthError(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set to use the alpaca data provider"
            )

        try:
            from alpaca.data.historical.option import OptionHistoricalDataClient
            from alpaca.data.historical.stock import StockHistoricalDataClient
            from alpaca.trading.client import TradingClient
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ConfigurationError(
                "alpaca-py is not installed. Install with: pip install 'imperalx[alpaca]'"
            ) from exc

        key, sec = self.secrets.alpaca_api_key, self.secrets.alpaca_secret_key
        self._stock = StockHistoricalDataClient(key, sec)
        self._option = OptionHistoricalDataClient(key, sec)
        self._trading = TradingClient(key, sec, paper=True)
        self._cache = DiskCache(
            config.runtime.cache_dir,
            ttl_seconds=config.data.cache_ttl_seconds,
            enabled=config.data.cache_enabled,
        )
        log.info("alpaca data provider ready", paper=True, base_url=self.secrets.alpaca_base_url)

    # ---- error mapping --------------------------------------------------

    @staticmethod
    def _call(what: str, fn: Any, **ctx: Any) -> Any:
        """Invoke an SDK call, translating failures into structured errors."""
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - deliberately re-raised, never swallowed
            text = f"{type(exc).__name__}: {exc}".lower()
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if status in (401, 403) or "unauthor" in text or "forbidden" in text:
                raise ProviderAuthError(f"alpaca auth failed during {what}", **ctx) from exc
            if status == 429 or "rate limit" in text or "too many requests" in text:
                raise ProviderRateLimitError(f"alpaca rate limit during {what}", **ctx) from exc
            if "timeout" in text or "timed out" in text:
                raise ProviderTimeoutError(f"alpaca timeout during {what}", **ctx) from exc
            if status == 404 or "not found" in text:
                raise DataUnavailableError(f"alpaca has no data for {what}", **ctx) from exc
            if "validation" in text or "pydantic" in text:
                raise MalformedResponseError(
                    f"alpaca returned an unparseable payload for {what}", **ctx
                ) from exc
            raise DataUnavailableError(f"alpaca call failed during {what}: {exc}", **ctx) from exc

    # ---- underlying -----------------------------------------------------

    def get_bars(self, symbol: str, start: date, end: date, timeframe: str = "1Day") -> list[Bar]:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        if timeframe not in _TIMEFRAME_MAP:
            raise ConfigurationError(
                f"unsupported timeframe '{timeframe}'", supported=list(_TIMEFRAME_MAP)
            )
        amount, unit = _TIMEFRAME_MAP[timeframe]
        tf = TimeFrame(amount, getattr(TimeFrameUnit, unit))

        key = stable_key(symbol=symbol, start=start, end=end, tf=timeframe)
        cached = self._cache.get("bars", key)
        if cached is not None:
            return list(cached)

        req = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=tf,
            start=datetime.combine(start, datetime.min.time(), tzinfo=UTC),
            end=datetime.combine(end, datetime.max.time(), tzinfo=UTC),
            feed="iex",  # paper accounts default to IEX; SIP requires a subscription
        )
        raw = self._call(
            "get_stock_bars",
            lambda: self._stock.get_stock_bars(req),
            symbol=symbol,
            start=str(start),
            end=str(end),
        )

        rows = raw.data.get(symbol.upper(), []) if hasattr(raw, "data") else []
        bars: list[Bar] = []
        for r in rows:
            try:
                bars.append(
                    Bar(
                        symbol=symbol.upper(),
                        timestamp=_as_utc(r.timestamp),
                        open=float(r.open),
                        high=float(r.high),
                        low=float(r.low),
                        close=float(r.close),
                        volume=float(r.volume or 0),
                        vwap=float(r.vwap) if getattr(r, "vwap", None) else None,
                        trade_count=int(r.trade_count) if getattr(r, "trade_count", None) else None,
                    )
                )
            except (TypeError, ValueError) as exc:
                raise MalformedResponseError(
                    "unparseable bar from alpaca", symbol=symbol, error=str(exc)
                ) from exc

        if not bars:
            raise DataUnavailableError(
                "alpaca returned no bars", symbol=symbol, start=str(start), end=str(end)
            )
        bars.sort(key=lambda b: b.timestamp)
        self._cache.set("bars", key, bars)
        return bars

    def get_latest_quote(self, symbol: str, asof: datetime) -> Quote:
        from alpaca.data.requests import StockLatestQuoteRequest

        req = StockLatestQuoteRequest(symbol_or_symbols=symbol.upper(), feed="iex")
        raw = self._call(
            "get_stock_latest_quote", lambda: self._stock.get_stock_latest_quote(req), symbol=symbol
        )
        q = raw.get(symbol.upper()) if isinstance(raw, dict) else None
        if q is None:
            raise DataUnavailableError("no latest quote", symbol=symbol)

        ts = _as_utc(q.timestamp)
        self._assert_fresh(symbol, ts, asof)
        return Quote(
            symbol=symbol.upper(),
            timestamp=ts,
            bid=float(q.bid_price or 0),
            ask=float(q.ask_price or 0),
            bid_size=int(q.bid_size or 0),
            ask_size=int(q.ask_size or 0),
        )

    def get_underlying_price(self, symbol: str, asof: datetime) -> float:
        quote = self.get_latest_quote(symbol, asof)
        if quote.mid > 0:
            return quote.mid
        bars = self.get_bars(symbol, asof.date() - timedelta(days=7), asof.date())
        if not bars:
            raise DataUnavailableError("cannot resolve underlying price", symbol=symbol)
        return bars[-1].close

    def _assert_fresh(self, symbol: str, ts: datetime, asof: datetime) -> None:
        age = (asof - ts).total_seconds()
        limit = self.config.data.quote_staleness_seconds
        if age > limit:
            raise StaleDataError(
                "quote older than the configured staleness bound",
                symbol=symbol,
                age_seconds=round(age),
                limit_seconds=limit,
            )

    # ---- options --------------------------------------------------------

    def get_option_chain(self, symbol: str, asof: datetime) -> OptionChain:
        """Fetch contracts in the configured DTE/strike window, then their quotes.

        Two upstream calls: the trading API lists contracts, the options data API
        supplies the snapshot (quote, greeks, IV).  Contracts without a usable
        two-sided quote are kept but flagged — the liquidity gate, not this
        layer, decides whether they are tradeable.
        """
        from alpaca.trading.requests import GetOptionContractsRequest

        spot = self.get_underlying_price(symbol, asof)
        opts = self.config.options
        band = opts.strikes.moneyness_band

        key = stable_key(
            symbol=symbol, asof=asof.replace(second=0, microsecond=0), spot=round(spot, 2)
        )
        cached = self._cache.get("chain", key)
        if isinstance(cached, OptionChain):
            return cached

        req = GetOptionContractsRequest(
            underlying_symbols=[symbol.upper()],
            expiration_date_gte=asof.date() + timedelta(days=opts.expirations.min_dte),
            expiration_date_lte=asof.date() + timedelta(days=opts.expirations.max_dte),
            strike_price_gte=str(round(spot * (1 - band), 2)),
            strike_price_lte=str(round(spot * (1 + band), 2)),
            limit=1000,
        )
        listing = self._call(
            "get_option_contracts", lambda: self._trading.get_option_contracts(req), symbol=symbol
        )
        raw_contracts = getattr(listing, "option_contracts", None) or []
        if not raw_contracts:
            raise OptionChainError(
                "alpaca listed no option contracts in window", symbol=symbol, asof=asof.isoformat()
            )

        occ_symbols = [c.symbol for c in raw_contracts]
        snapshots = self._fetch_snapshots(occ_symbols)

        contracts: list[OptionContract] = []
        for c in raw_contracts:
            snap = snapshots.get(c.symbol)
            quote = _quote_from_snapshot(c.symbol, snap, asof)
            greeks, iv = _greeks_from_snapshot(snap)
            try:
                contracts.append(
                    OptionContract(
                        symbol=c.symbol,
                        underlying=symbol.upper(),
                        expiration=c.expiration_date,
                        strike=float(c.strike_price),
                        right=OptionRight.CALL
                        if str(c.type).lower().endswith("call")
                        else OptionRight.PUT,
                        multiplier=int(float(c.size or 100)),
                        quote=quote,
                        open_interest=int(float(c.open_interest or 0)),
                        volume=_daily_volume(snap),
                        implied_volatility=iv,
                        greeks=greeks,
                    )
                )
            except (TypeError, ValueError) as exc:
                raise MalformedResponseError(
                    "unparseable option contract", occ=c.symbol, error=str(exc)
                ) from exc

        chain = OptionChain(
            underlying=symbol.upper(),
            asof=asof,
            underlying_price=spot,
            contracts=tuple(contracts),
        )
        quoted = sum(1 for c in contracts if c.is_quoted)
        log.info("fetched option chain", symbol=symbol, contracts=len(contracts), quoted=quoted)
        if quoted == 0:
            raise OptionChainError(
                "no contract in the chain has a two-sided quote",
                symbol=symbol,
                contracts=len(contracts),
            )
        self._cache.set("chain", key, chain)
        return chain

    def _fetch_snapshots(self, occ_symbols: list[str]) -> dict[str, Any]:
        from alpaca.data.requests import OptionSnapshotRequest

        out: dict[str, Any] = {}
        for i in range(0, len(occ_symbols), 100):  # API caps symbols per request
            batch = occ_symbols[i : i + 100]
            req = OptionSnapshotRequest(symbol_or_symbols=batch)
            raw = self._call(
                "get_option_snapshot",
                lambda r=req: self._option.get_option_snapshot(r),
                batch=len(batch),
            )
            if isinstance(raw, dict):
                out.update(raw)
        return out

    def get_events(self, symbol: str, asof: datetime, horizon_days: int = 30) -> list[EventData]:  # type: ignore[override]
        """Alpaca has no earnings calendar endpoint; the event layer supplies it.

        Returning ``[]`` here is honest: this provider genuinely does not know.
        See :mod:`imperalx.events.earnings` for where events actually come from.
        """
        return []

    # ---- lifecycle ------------------------------------------------------

    def health_check(self) -> dict[str, object]:
        account = self._call("get_account", lambda: self._trading.get_account())
        return {
            "provider": self.name,
            "status": "ok",
            "supports_options": True,
            "account_number": str(getattr(account, "account_number", ""))[-4:].rjust(8, "*"),
            "paper": True,
            "options_trading_level": getattr(account, "options_trading_level", None),
            "options_approved_level": getattr(account, "options_approved_level", None),
            "cache": self._cache.stats(),
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_utc(ts: Any) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=UTC)
    raise MalformedResponseError("expected a datetime timestamp", got=type(ts).__name__)


def _quote_from_snapshot(occ: str, snap: Any, asof: datetime) -> Quote | None:
    q = getattr(snap, "latest_quote", None) if snap else None
    if q is None:
        return None
    try:
        return Quote(
            symbol=occ,
            timestamp=_as_utc(q.timestamp) if getattr(q, "timestamp", None) else asof,
            bid=float(q.bid_price or 0),
            ask=float(q.ask_price or 0),
            bid_size=int(q.bid_size or 0),
            ask_size=int(q.ask_size or 0),
        )
    except (TypeError, ValueError) as exc:
        raise MalformedResponseError("unparseable option quote", occ=occ, error=str(exc)) from exc


def _greeks_from_snapshot(snap: Any) -> tuple[Greeks, float | None]:
    g = getattr(snap, "greeks", None) if snap else None
    iv = getattr(snap, "implied_volatility", None) if snap else None
    if g is None:
        return Greeks(), (float(iv) if iv else None)
    return (
        Greeks(
            delta=_f(getattr(g, "delta", None)),
            gamma=_f(getattr(g, "gamma", None)),
            theta=_f(getattr(g, "theta", None)),
            vega=_f(getattr(g, "vega", None)),
            rho=_f(getattr(g, "rho", None)),
        ),
        float(iv) if iv else None,
    )


def _f(v: Any) -> float | None:
    return None if v is None else float(v)


def _daily_volume(snap: Any) -> int:
    """Today's traded volume for a contract, or 0 when the snapshot omits it."""
    daily_bar = getattr(snap, "daily_bar", None) if snap else None
    volume = getattr(daily_bar, "volume", None) if daily_bar else None
    try:
        return int(float(volume)) if volume is not None else 0
    except (TypeError, ValueError):
        return 0


__all__ = ["AlpacaDataProvider"]
