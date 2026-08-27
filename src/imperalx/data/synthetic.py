"""Deterministic synthetic market generator.

**This is simulated data, not market history.**  Nothing measured against it is
evidence about real markets.  It exists so that the quant engines, strategy
plugins, backtester, risk engine and agent graph can be exercised end-to-end in
CI with no credentials, no network and no vendor licence — and so that a new
teammate can clone the repo and get a green test run in one command.

What it models (deliberately, and only this much):

* **Price** — GBM with a slow-moving drift regime and a stochastic-volatility
  factor, so trend and volatility regimes actually alternate and the regime
  classifier has something real to classify.
* **Earnings** — a quarterly calendar per symbol, with an IV run-up into the
  event and an IV crush plus a jump on the event day.
* **IV surface** — ATM term structure (upward sloping in calm, inverted into an
  event) plus a monotone put skew.  Prices come from Black–Scholes on that
  surface, so IV inverted back out of a synthetic quote round-trips.
* **Microstructure** — bid/ask spreads that widen away from the money and in
  low-priced contracts, plus open interest and volume that decay with distance
  from ATM.

What it does **not** model: dividends, early exercise, jumps outside events,
liquidity crises, correlated cross-asset moves, or a realistic order book.
Those absences are the main reason synthetic backtest numbers must never be
reported as strategy evidence (see ``docs/backtesting.md``).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import numpy as np

from imperalx.data.schemas import (
    Bar,
    EventData,
    EventType,
    OptionChain,
    OptionContract,
    OptionRight,
    Quote,
)
from imperalx.errors import DataUnavailableError
from imperalx.options import greeks as bs

TRADING_DAYS = 252
MARKET_CLOSE = time(16, 0)


def _seed_for(symbol: str, salt: str = "") -> int:
    digest = hashlib.sha256(f"{symbol}|{salt}".encode()).hexdigest()
    return int(digest[:8], 16)


@dataclass(frozen=True, slots=True)
class SymbolProfile:
    """Per-symbol simulation parameters. Derived deterministically from the ticker."""

    symbol: str
    start_price: float
    annual_drift: float
    base_vol: float
    vol_of_vol: float
    vol_mean_reversion: float
    earnings_move: float  # typical absolute one-day earnings gap
    iv_premium: float  # structural IV-over-RV premium
    sector: str

    @classmethod
    def for_symbol(cls, symbol: str) -> SymbolProfile:
        rng = np.random.default_rng(_seed_for(symbol, "profile"))
        index_like = symbol.upper() in {"SPY", "QQQ", "IWM", "DIA"}
        sectors = ["technology", "consumer", "financials", "healthcare", "energy", "index"]
        return cls(
            symbol=symbol.upper(),
            start_price=float(rng.uniform(80.0, 420.0)),
            annual_drift=float(rng.uniform(0.02, 0.12))
            if index_like
            else float(rng.uniform(-0.05, 0.20)),
            base_vol=float(rng.uniform(0.11, 0.17))
            if index_like
            else float(rng.uniform(0.22, 0.45)),
            vol_of_vol=float(rng.uniform(0.35, 0.75)),
            vol_mean_reversion=float(rng.uniform(2.0, 6.0)),
            earnings_move=0.0 if index_like else float(rng.uniform(0.04, 0.09)),
            iv_premium=float(rng.uniform(1.02, 1.12)),
            sector="index" if index_like else sectors[int(rng.integers(0, 5))],
        )


class SyntheticMarket:
    """Generates one deterministic world per ``(symbol, seed)``.

    The whole price path is generated once, up front, for a fixed window.  Every
    later query slices that path — which is what makes point-in-time correctness
    trivially enforceable: a request for ``asof`` simply never sees indices past
    ``asof``.
    """

    def __init__(
        self,
        symbol: str,
        start: date,
        end: date,
        *,
        seed: int | None = None,
        risk_free_rate: float = 0.043,
    ) -> None:
        self.symbol = symbol.upper()
        self.profile = SymbolProfile.for_symbol(self.symbol)
        self.start = start
        self.end = end
        self.risk_free_rate = risk_free_rate
        self._seed = seed if seed is not None else _seed_for(self.symbol, "path")
        self.dates: list[date] = _trading_days(start, end)
        if len(self.dates) < 2:
            raise DataUnavailableError(
                "synthetic window too short", symbol=symbol, start=str(start), end=str(end)
            )
        self.earnings: list[date] = self._earnings_calendar()
        self._closes, self._vols = self._simulate_path()
        self._bars: dict[date, Bar] = self._build_bars()
        self._index = {d: i for i, d in enumerate(self.dates)}

    # -- calendar ---------------------------------------------------------

    def _earnings_calendar(self) -> list[date]:
        if self.profile.earnings_move <= 0:
            return []
        rng = np.random.default_rng(_seed_for(self.symbol, "earnings"))
        offset = int(rng.integers(5, 60))
        out: list[date] = []
        cursor = self.dates[0] + timedelta(days=offset)
        while cursor <= self.dates[-1]:
            nearest = min(self.dates, key=lambda d: abs((d - cursor).days))
            if nearest not in out:
                out.append(nearest)
            cursor += timedelta(days=91)
        return sorted(out)

    # -- path -------------------------------------------------------------

    def _simulate_path(self) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.dates)
        rng = np.random.default_rng(self._seed)
        dt = 1.0 / TRADING_DAYS
        p = self.profile

        # Ornstein-Uhlenbeck log-variance -> volatility clustering
        log_v = np.empty(n)
        log_v[0] = math.log(p.base_vol)
        shocks = rng.standard_normal(n)
        for i in range(1, n):
            log_v[i] = (
                log_v[i - 1]
                + p.vol_mean_reversion * (math.log(p.base_vol) - log_v[i - 1]) * dt
                + p.vol_of_vol * math.sqrt(dt) * shocks[i]
            )
        vols = np.exp(log_v)

        # Slow drift regime: sign flips every few months
        regime_rng = np.random.default_rng(_seed_for(self.symbol, "regime"))
        drift = np.empty(n)
        i = 0
        while i < n:
            length = int(regime_rng.integers(25, 90))
            sign = 1.0 if regime_rng.random() > 0.42 else -1.0
            strength = float(regime_rng.uniform(0.5, 2.0))
            drift[i : i + length] = p.annual_drift * sign * strength
            i += length

        z = rng.standard_normal(n)
        earnings_idx = {self.dates.index(d) for d in self.earnings if d in self.dates}
        log_ret = np.empty(n)
        log_ret[0] = 0.0
        for i in range(1, n):
            base = (drift[i] - 0.5 * vols[i] ** 2) * dt + vols[i] * math.sqrt(dt) * z[i]
            if i in earnings_idx:
                gap_rng = np.random.default_rng(self._seed + i)
                gap = float(gap_rng.normal(0.0, p.earnings_move))
                base += gap
            log_ret[i] = base

        closes = p.start_price * np.exp(np.cumsum(log_ret))
        return closes, vols

    def _build_bars(self) -> dict[date, Bar]:
        rng = np.random.default_rng(self._seed + 7)
        bars: dict[date, Bar] = {}
        for i, d in enumerate(self.dates):
            close = float(self._closes[i])
            prev = float(self._closes[i - 1]) if i > 0 else close
            daily_vol = float(self._vols[i]) / math.sqrt(TRADING_DAYS)
            open_ = prev * (1.0 + float(rng.normal(0.0, daily_vol * 0.35)))
            hi_extra = abs(float(rng.normal(0.0, daily_vol * 0.6)))
            lo_extra = abs(float(rng.normal(0.0, daily_vol * 0.6)))
            high = max(open_, close) * (1.0 + hi_extra)
            low = min(open_, close) * (1.0 - lo_extra)
            volume = float(rng.lognormal(15.0, 0.45))
            bars[d] = Bar(
                symbol=self.symbol,
                timestamp=datetime.combine(d, MARKET_CLOSE, tzinfo=UTC),
                open=round(max(0.01, open_), 4),
                high=round(max(0.01, high), 4),
                low=round(max(0.01, low), 4),
                close=round(max(0.01, close), 4),
                volume=round(volume, 0),
                vwap=round((open_ + high + low + close) / 4.0, 4),
                trade_count=int(volume / 180),
            )
        return bars

    # -- public queries ---------------------------------------------------

    def price_on(self, d: date) -> float:
        idx = self._nearest_index(d)
        return float(self._closes[idx])

    def bars_through(self, asof: date, lookback: int | None = None) -> list[Bar]:
        """Bars at or before ``asof`` — never after. This is the look-ahead guard."""
        out = [self._bars[d] for d in self.dates if d <= asof]
        return out[-lookback:] if lookback else out

    def realized_vol_on(self, d: date) -> float:
        return float(self._vols[self._nearest_index(d)])

    def next_earnings(self, asof: date) -> date | None:
        future = [d for d in self.earnings if d >= asof]
        return future[0] if future else None

    def events(self, asof: datetime, horizon_days: int = 30) -> list[EventData]:
        out: list[EventData] = []
        limit = asof.date() + timedelta(days=horizon_days)
        for d in self.earnings:
            if asof.date() <= d <= limit:
                # Importance rises as the event approaches; scaled by typical move size.
                days_out = max(0, (d - asof.date()).days)
                proximity = 1.0 - min(1.0, days_out / 30.0)
                importance = min(1.0, 0.45 + 0.35 * proximity + 4.0 * self.profile.earnings_move)
                out.append(
                    EventData(
                        symbol=self.symbol,
                        event_type=EventType.EARNINGS,
                        event_timestamp=datetime.combine(d, MARKET_CLOSE, tzinfo=UTC),
                        importance=round(min(1.0, importance), 3),
                        source="synthetic_calendar",
                        description=f"{self.symbol} quarterly earnings (simulated)",
                        confirmed=True,
                    )
                )
        return out

    # -- implied volatility surface ---------------------------------------

    def atm_iv(self, asof: date, expiration: date) -> float:
        """ATM implied vol for one expiration, on the simulated surface."""
        rv = self.realized_vol_on(asof)
        dte = max(1, (expiration - asof).days)

        # Term structure: modest upward slope in calm markets.
        term = 1.0 + 0.10 * math.log(max(dte, 5) / 30.0)

        # Event: IV run-up before earnings, inverted front month, crush after.
        event_bump = 1.0
        nxt = self.next_earnings(asof)
        if nxt is not None:
            days_to_event = (nxt - asof).days
            if 0 <= days_to_event <= 21:
                proximity = 1.0 - days_to_event / 21.0
                covers_event = expiration >= nxt
                if covers_event:
                    # Front expirations that span the event carry the most extra vol.
                    concentration = min(1.0, 30.0 / max(dte, 5))
                    event_bump = 1.0 + 0.55 * proximity * concentration
                    term = 1.0 - 0.06 * math.log(max(dte, 5) / 30.0)  # inversion

        iv = rv * self.profile.iv_premium * term * event_bump
        return float(min(3.0, max(0.05, iv)))

    def iv_for(
        self,
        asof: date,
        expiration: date,
        strike: float,
        right: OptionRight,  # noqa: ARG002 - see below
    ) -> float:
        """Skewed IV for a specific strike.

        ``right`` is part of the signature but deliberately unused: put-call
        parity forces a call and a put at the same strike and expiration to share
        an implied volatility. Generating different IVs per right would produce a
        chain with arbitrage in it, which the IV solver would then dutifully
        invert into nonsense. The parameter stays so callers read naturally and so
        a future smile model that *does* differentiate has somewhere to put it.
        """
        spot = self.price_on(asof)
        atm = self.atm_iv(asof, expiration)
        if spot <= 0:
            return atm
        moneyness = math.log(strike / spot)
        dte = max(1, (expiration - asof).days)
        # Skew steepens as expiry approaches; puts bid over calls.
        skew_slope = 0.55 * math.sqrt(30.0 / dte)
        smile = 0.9 * moneyness * moneyness
        iv = atm * (1.0 - skew_slope * moneyness + smile)
        return float(min(3.0, max(0.03, iv)))

    # -- option chain -----------------------------------------------------

    def option_chain(
        self,
        asof: datetime,
        *,
        min_dte: int = 7,
        max_dte: int = 60,
        moneyness_band: float = 0.25,
        strike_step_pct: float = 0.01,
    ) -> OptionChain:
        d = asof.date()
        spot = self.price_on(d)
        expirations = _monthly_and_weekly_expirations(d, min_dte, max_dte)
        contracts: list[OptionContract] = []
        rng = np.random.default_rng(_seed_for(self.symbol, f"chain{d.isoformat()}"))

        step = max(0.5, round(spot * strike_step_pct * 2) / 2)  # half-dollar grid
        lo = spot * (1.0 - moneyness_band)
        hi = spot * (1.0 + moneyness_band)
        strikes = [round(k / step) * step for k in np.arange(lo, hi + step, step)]
        strikes = sorted({round(k, 2) for k in strikes if k > 0})

        for expiration in expirations:
            dte = (expiration - d).days
            T = bs.year_fraction(dte)
            exp_tag = f"{expiration:%y%m%d}"
            for strike in strikes:
                for right in (OptionRight.CALL, OptionRight.PUT):
                    iv = self.iv_for(d, expiration, strike, right)
                    theo = bs.price(spot, strike, T, self.risk_free_rate, iv, right)
                    if theo < 0.02:
                        continue
                    g = bs.greeks(spot, strike, T, self.risk_free_rate, iv, right)
                    occ = f"{self.symbol}{exp_tag}{right.value[0].upper()}{int(strike * 1000):08d}"
                    quote = self._synth_quote(occ, asof, theo, spot, strike, dte, rng)
                    oi, vol = self._synth_depth(spot, strike, dte, rng)
                    # `model_construct` skips validation. Safe and deliberate here:
                    # every field is produced by this file, and validating ~1000
                    # contracts per simulated day dominates backtest runtime.
                    # Data crossing a *provider* boundary is always validated.
                    contracts.append(
                        OptionContract.model_construct(
                            symbol=occ,
                            underlying=self.symbol,
                            expiration=expiration,
                            strike=float(strike),
                            right=right,
                            multiplier=100,
                            quote=quote,
                            open_interest=oi,
                            volume=vol,
                            implied_volatility=round(iv, 6),
                            greeks=g,
                        )
                    )

        return OptionChain.model_construct(
            underlying=self.symbol,
            asof=asof,
            underlying_price=round(spot, 4),
            contracts=tuple(contracts),
        )

    def _synth_quote(
        self,
        occ: str,
        asof: datetime,
        theo: float,
        spot: float,
        strike: float,
        dte: int,
        rng: np.random.Generator,
    ) -> Quote:
        # Spread widens away from ATM, in cheap contracts, and in short-dated ones.
        distance = abs(math.log(strike / spot)) if spot > 0 else 0.0
        rel = 0.012 + 0.22 * distance + 0.05 / max(theo, 0.05) ** 0.5
        rel += 0.010 * max(0.0, (10 - dte) / 10.0)
        rel = min(0.35, rel)
        half = max(0.01, theo * rel / 2.0)
        bid = max(0.01, round((theo - half) * 100) / 100)
        ask = max(bid + 0.01, round((theo + half) * 100) / 100)
        return Quote.model_construct(
            symbol=occ,
            timestamp=asof,
            bid=bid,
            ask=ask,
            bid_size=int(rng.integers(1, 60)),
            ask_size=int(rng.integers(1, 60)),
            last=round((bid + ask) / 2, 2),
        )

    def _synth_depth(
        self, spot: float, strike: float, dte: int, rng: np.random.Generator
    ) -> tuple[int, int]:
        distance = abs(math.log(strike / spot)) if spot > 0 else 0.0
        decay = math.exp(-((distance / 0.10) ** 2))
        dte_factor = math.exp(-abs(dte - 30) / 45.0)
        base_oi = 9000 * decay * dte_factor
        oi = int(max(0, rng.normal(base_oi, base_oi * 0.35 + 25)))
        vol = int(max(0, rng.normal(oi * 0.12, oi * 0.08 + 5)))
        return oi, vol

    def price_contract(self, occ: str, asof: datetime) -> OptionContract | None:
        """Price one contract by OCC symbol, regardless of the strike band.

        Used to mark open positions whose legs have drifted outside the chain
        the analyzer would generate today. Returns ``None`` for a contract that
        has already expired or belongs to another underlying — never a guess.
        """
        from imperalx.errors import ContractNotFoundError
        from imperalx.options.contracts import parse_occ

        try:
            parsed = parse_occ(occ)
        except ContractNotFoundError:
            return None
        if parsed.underlying != self.symbol:
            return None

        d = asof.date()
        dte = (parsed.expiration - d).days
        if dte < 0:
            return None

        spot = self.price_on(d)
        iv = self.iv_for(d, parsed.expiration, parsed.strike, parsed.right)
        T = bs.year_fraction(dte)
        theo = bs.price(spot, parsed.strike, T, self.risk_free_rate, iv, parsed.right)
        g = bs.greeks(spot, parsed.strike, T, self.risk_free_rate, iv, parsed.right)
        rng = np.random.default_rng(_seed_for(occ, d.isoformat()))
        quote = self._synth_quote(
            occ, asof, max(theo, 0.005), spot, parsed.strike, max(dte, 0), rng
        )
        oi, vol = self._synth_depth(spot, parsed.strike, max(dte, 1), rng)
        return OptionContract.model_construct(
            symbol=occ,
            underlying=self.symbol,
            expiration=parsed.expiration,
            strike=parsed.strike,
            right=parsed.right,
            multiplier=100,
            quote=quote,
            open_interest=oi,
            volume=vol,
            implied_volatility=round(iv, 6),
            greeks=g,
        )

    # -- helpers ----------------------------------------------------------

    def _nearest_index(self, d: date) -> int:
        idx = self._index.get(d)
        if idx is not None:
            return idx
        prior = [i for i, dd in enumerate(self.dates) if dd <= d]
        if not prior:
            raise DataUnavailableError(
                "date precedes the simulated window", symbol=self.symbol, requested=str(d)
            )
        return prior[-1]


# ---------------------------------------------------------------------------
# Calendar helpers
# ---------------------------------------------------------------------------

# Simplified US market holidays; enough for research realism, not a trading calendar.
_FIXED_HOLIDAYS = {(1, 1), (7, 4), (12, 25)}


def _is_trading_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    return (d.month, d.day) not in _FIXED_HOLIDAYS


def _trading_days(start: date, end: date) -> list[date]:
    out: list[date] = []
    cursor = start
    while cursor <= end:
        if _is_trading_day(cursor):
            out.append(cursor)
        cursor += timedelta(days=1)
    return out


def _third_friday(year: int, month: int) -> date:
    d = date(year, month, 1)
    offset = (4 - d.weekday()) % 7
    return d + timedelta(days=offset + 14)


def _monthly_and_weekly_expirations(asof: date, min_dte: int, max_dte: int) -> list[date]:
    """Weekly (Friday) plus standard monthly expirations inside the DTE window."""
    out: set[date] = set()
    cursor = asof + timedelta(days=1)
    horizon = asof + timedelta(days=max_dte)
    while cursor <= horizon:
        if cursor.weekday() == 4 and _is_trading_day(cursor):
            out.add(cursor)
        cursor += timedelta(days=1)
    for months_ahead in range(0, 4):
        y = asof.year + (asof.month - 1 + months_ahead) // 12
        m = (asof.month - 1 + months_ahead) % 12 + 1
        out.add(_third_friday(y, m))
    return sorted(d for d in out if min_dte <= (d - asof).days <= max_dte)


__all__ = ["SymbolProfile", "SyntheticMarket"]
