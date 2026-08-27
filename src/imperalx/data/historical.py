"""Offline data provider backed by fixtures or the synthetic generator.

Resolution order for a symbol:

1. ``data/fixtures/<SYMBOL>_bars.csv`` if present — real recorded history.
2. Otherwise the deterministic :class:`~imperalx.data.synthetic.SyntheticMarket`.

Either way the provider is **point-in-time honest**: every accessor filters to
rows at or before ``asof``.  A backtest that asks for tomorrow's bar gets an
exception, not a number.

Option chains are only available from the synthetic path unless a chain fixture
is supplied, because historical option quotes are a licensed data product this
repository does not ship.  ``docs/backtesting.md`` explains what that means for
the credibility of any result produced here.
"""

from __future__ import annotations

import csv
from collections import OrderedDict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from imperalx.config import AppConfig
from imperalx.data.base import DataProvider
from imperalx.data.cache import DiskCache
from imperalx.data.schemas import Bar, EventData, OptionChain, OptionContract, Quote
from imperalx.data.synthetic import SyntheticMarket
from imperalx.errors import ContractNotFoundError, DataUnavailableError, InsufficientDataError
from imperalx.logging import get_logger
from imperalx.options.contracts import parse_occ

log = get_logger("data.historical")

DEFAULT_WINDOW_START = date(2022, 1, 3)
DEFAULT_WINDOW_END = date(2027, 12, 31)


class FixtureDataProvider(DataProvider):
    """Deterministic, offline, credential-free market data."""

    name = "fixture"
    supports_options = True

    def __init__(
        self,
        config: AppConfig,
        *,
        fixture_dir: Path | None = None,
        window: tuple[date, date] | None = None,
    ) -> None:
        self.config = config
        self.fixture_dir = fixture_dir or (config.runtime.data_dir / "fixtures")
        self.window = window or (DEFAULT_WINDOW_START, DEFAULT_WINDOW_END)
        self._markets: dict[str, SyntheticMarket] = {}
        self._csv_bars: dict[str, list[Bar]] = {}
        self._cache = DiskCache(
            config.runtime.cache_dir,
            ttl_seconds=config.data.cache_ttl_seconds,
            enabled=False,  # deterministic generator; the disk cache adds nothing
        )
        # In-memory chain memo. The generator is deterministic, so a chain for
        # ``(symbol, date)`` never changes — and a backtest asks for the same one
        # several times per simulated day (mark, manage, decide). Building a
        # ~1000-contract chain costs tens of milliseconds, so without this a
        # multi-year run spends most of its time regenerating identical data.
        self._chain_memo: OrderedDict[tuple[str, date], OptionChain] = OrderedDict()
        self._chain_memo_limit = 512

    # ---- sources --------------------------------------------------------

    def _market(self, symbol: str) -> SyntheticMarket:
        key = symbol.upper()
        if key not in self._markets:
            self._markets[key] = SyntheticMarket(
                key,
                self.window[0],
                self.window[1],
                risk_free_rate=self.config.volatility.implied.risk_free_rate,
            )
        return self._markets[key]

    def _fixture_bars(self, symbol: str) -> list[Bar] | None:
        key = symbol.upper()
        if key in self._csv_bars:
            return self._csv_bars[key]
        path = self.fixture_dir / f"{key}_bars.csv"
        if not path.exists():
            return None
        bars: list[Bar] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row_no, row in enumerate(csv.DictReader(fh), start=2):
                try:
                    ts = datetime.fromisoformat(row["timestamp"])
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=UTC)
                    bars.append(
                        Bar(
                            symbol=key,
                            timestamp=ts,
                            open=float(row["open"]),
                            high=float(row["high"]),
                            low=float(row["low"]),
                            close=float(row["close"]),
                            volume=float(row.get("volume", 0) or 0),
                        )
                    )
                except (KeyError, ValueError) as exc:
                    raise DataUnavailableError(
                        "malformed bar fixture row", path=str(path), row=row_no, error=str(exc)
                    ) from exc
        bars.sort(key=lambda b: b.timestamp)
        self._csv_bars[key] = bars
        log.info("loaded bar fixture", symbol=key, rows=len(bars), path=str(path))
        return bars

    # ---- DataProvider ---------------------------------------------------

    def get_bars(self, symbol: str, start: date, end: date, timeframe: str = "1Day") -> list[Bar]:
        if timeframe != "1Day":
            raise DataUnavailableError(
                "fixture provider only serves daily bars", symbol=symbol, timeframe=timeframe
            )
        fixture = self._fixture_bars(symbol)
        if fixture is not None:
            return [b for b in fixture if start <= b.timestamp.date() <= end]
        market = self._market(symbol)
        return [b for b in market.bars_through(end) if b.timestamp.date() >= start]

    def get_bars_through(self, symbol: str, asof: date, lookback: int) -> list[Bar]:
        """The point-in-time accessor engines should prefer.

        Guarantees no bar after ``asof`` is returned, and raises when there is
        not enough history rather than silently returning a short series.
        """
        start = asof - timedelta(days=int(lookback * 2.2) + 20)
        bars = self.get_bars(symbol, start, asof)
        bars = [b for b in bars if b.timestamp.date() <= asof]
        if len(bars) < lookback:
            raise InsufficientDataError(
                "not enough history for requested lookback",
                symbol=symbol,
                asof=str(asof),
                have=len(bars),
                need=lookback,
            )
        return bars[-lookback:]

    def get_latest_quote(self, symbol: str, asof: datetime) -> Quote:
        price = self.get_underlying_price(symbol, asof)
        half = max(0.01, price * 0.0002)
        return Quote(
            symbol=symbol.upper(),
            timestamp=asof,
            bid=round(price - half, 4),
            ask=round(price + half, 4),
            bid_size=100,
            ask_size=100,
            last=round(price, 4),
        )

    def get_underlying_price(self, symbol: str, asof: datetime) -> float:
        fixture = self._fixture_bars(symbol)
        if fixture is not None:
            eligible = [b for b in fixture if b.timestamp <= asof]
            if not eligible:
                raise DataUnavailableError(
                    "no fixture bar at or before asof", symbol=symbol, asof=asof.isoformat()
                )
            return eligible[-1].close
        return self._market(symbol).price_on(asof.date())

    def get_option_chain(self, symbol: str, asof: datetime) -> OptionChain:
        if self._fixture_bars(symbol) is not None:
            raise DataUnavailableError(
                "bar fixtures supplied without a matching option-chain fixture; "
                "historical option quotes are not bundled with this repository",
                symbol=symbol,
            )
        opts = self.config.options
        memo_key = (symbol.upper(), asof.date())
        cached = self._chain_memo.get(memo_key)
        if cached is not None:
            self._chain_memo.move_to_end(memo_key)
            return cached

        chain = self._market(symbol).option_chain(
            asof,
            min_dte=opts.expirations.min_dte,
            max_dte=opts.expirations.max_dte,
            moneyness_band=opts.strikes.moneyness_band,
        )
        if chain.is_empty():
            raise DataUnavailableError(
                "empty synthetic chain", symbol=symbol, asof=asof.isoformat()
            )

        self._chain_memo[memo_key] = chain
        while len(self._chain_memo) > self._chain_memo_limit:
            self._chain_memo.popitem(last=False)
        return chain

    def price_contracts(self, occ_symbols: list[str], asof: datetime) -> dict[str, OptionContract]:
        """Price specific contracts, bypassing the chain's strike/DTE filters."""
        out: dict[str, OptionContract] = {}
        for occ in occ_symbols:
            try:
                parsed = parse_occ(occ)
            except ContractNotFoundError:
                continue
            if self._fixture_bars(parsed.underlying) is not None:
                continue  # no option data for fixture-backed symbols
            contract = self._market(parsed.underlying).price_contract(occ, asof)
            if contract is not None:
                out[occ] = contract
        return out

    def get_events(self, symbol: str, asof: datetime, horizon_days: int = 30) -> list[EventData]:
        if self._fixture_bars(symbol) is not None:
            return []
        return self._market(symbol).events(asof, horizon_days)

    def sector_for(self, symbol: str) -> str:
        """Sector label used by the risk engine's concentration checks."""
        if self._fixture_bars(symbol) is not None:
            return "unknown"
        return self._market(symbol).profile.sector

    def trading_days(self, symbol: str, start: date, end: date) -> list[date]:
        return [b.timestamp.date() for b in self.get_bars(symbol, start, end)]

    def health_check(self) -> dict[str, object]:
        return {
            "provider": self.name,
            "status": "ok",
            "supports_options": True,
            "mode": "fixture+synthetic",
            "fixture_dir": str(self.fixture_dir),
            "fixtures_present": sorted(p.name for p in self.fixture_dir.glob("*_bars.csv"))
            if self.fixture_dir.exists()
            else [],
            "warning": "synthetic data is simulated; results are not market evidence",
        }


__all__ = ["FixtureDataProvider"]
