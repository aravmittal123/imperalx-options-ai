"""Shared pytest fixtures.

Everything here is offline and deterministic. No test in this suite requires
credentials, a network connection, or a broker — that is a hard requirement
(spec §35), not a convenience: a test suite that needs an API key is a test
suite that stops running.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from imperalx.config import AppConfig, Secrets, load_config
from imperalx.data.feature_store import FeatureStore
from imperalx.data.historical import FixtureDataProvider
from imperalx.data.schemas import (
    Bar,
    EventData,
    EventRegime,
    EventType,
    Greeks,
    MarketCondition,
    OptionChain,
    OptionContract,
    OptionRight,
    OrderSide,
    PortfolioState,
    PositionIntent,
    Quote,
    RegimeState,
    TrendState,
    VolatilityRegime,
    VolatilityState,
)
from imperalx.strategies.models import OptionLeg, StrategyCandidate, build_candidate

ASOF = datetime(2025, 3, 14, 16, 0, tzinfo=UTC)
EXPIRATION = date(2025, 4, 17)
SPOT = 100.0


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def config() -> AppConfig:
    return load_config("backtest")


@pytest.fixture(scope="session")
def paper_config() -> AppConfig:
    return load_config("default")


@pytest.fixture
def secrets() -> Secrets:
    return Secrets(alpaca_paper=True, alpaca_base_url="https://paper-api.alpaca.markets")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def provider(config: AppConfig) -> FixtureDataProvider:
    return FixtureDataProvider(config)


@pytest.fixture
def store() -> FeatureStore:
    fs = FeatureStore.in_memory()
    yield fs
    fs.close()


@pytest.fixture
def bars() -> list[Bar]:
    """A deterministic 300-bar series with a mild uptrend and real intraday range."""
    import math

    out: list[Bar] = []
    price = 100.0
    for i in range(300):
        # Deterministic pseudo-noise; no RNG so the series never changes.
        wobble = math.sin(i * 0.37) * 0.9 + math.sin(i * 0.11) * 0.5
        price = max(1.0, price * (1.0 + 0.0004 + wobble * 0.004))
        high = price * (1.0 + abs(math.sin(i * 0.53)) * 0.008 + 0.002)
        low = price * (1.0 - abs(math.cos(i * 0.47)) * 0.008 - 0.002)
        open_ = (high + low) / 2
        out.append(
            Bar(
                symbol="TEST",
                timestamp=datetime(2024, 1, 2, 16, tzinfo=UTC)
                + __import__("datetime").timedelta(days=i),
                open=round(open_, 4),
                high=round(high, 4),
                low=round(low, 4),
                close=round(price, 4),
                volume=1_000_000 + i * 137,
            )
        )
    return out


def make_contract(
    strike: float,
    right: OptionRight,
    *,
    bid: float,
    ask: float,
    delta: float | None = None,
    open_interest: int = 5000,
    volume: int = 500,
    iv: float | None = 0.28,
    expiration: date = EXPIRATION,
    underlying: str = "TEST",
    bid_size: int = 30,
    ask_size: int = 30,
) -> OptionContract:
    """Build a fully-specified option contract for tests."""
    code = "C" if right is OptionRight.CALL else "P"
    occ = f"{underlying}{expiration:%y%m%d}{code}{int(strike * 1000):08d}"
    return OptionContract(
        symbol=occ,
        underlying=underlying,
        expiration=expiration,
        strike=strike,
        right=right,
        quote=Quote(
            symbol=occ, timestamp=ASOF, bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size
        ),
        open_interest=open_interest,
        volume=volume,
        implied_volatility=iv,
        greeks=Greeks(delta=delta, gamma=0.02, theta=-0.05, vega=0.12, rho=0.01),
    )


@pytest.fixture
def chain() -> OptionChain:
    """A symmetric, liquid, Black-Scholes-consistent chain around spot=100."""
    from imperalx.options import greeks as bs

    contracts: list[OptionContract] = []
    dte = (EXPIRATION - ASOF.date()).days
    T = bs.year_fraction(dte)
    for strike in [float(k) for k in range(80, 121)]:
        for right in (OptionRight.CALL, OptionRight.PUT):
            # Put skew of ~2.5 vol points between the 25-delta wings, which is
            # the realistic magnitude for an equity name.
            iv = 0.28 + 0.35 * max(0.0, (SPOT - strike) / SPOT)
            theo = bs.price(SPOT, strike, T, 0.043, iv, right)
            if theo < 0.02:
                continue
            half = max(0.01, theo * 0.02)
            contracts.append(
                make_contract(
                    strike,
                    right,
                    bid=round(max(0.01, theo - half), 2),
                    ask=round(theo + half, 2),
                    delta=bs.greeks(SPOT, strike, T, 0.043, iv, right).delta,
                    iv=iv,
                    open_interest=max(200, int(9000 * (1 - abs(strike - SPOT) / 40))),
                    volume=max(20, int(900 * (1 - abs(strike - SPOT) / 40))),
                )
            )
    return OptionChain(
        underlying="TEST", asof=ASOF, underlying_price=SPOT, contracts=tuple(contracts)
    )


@pytest.fixture
def illiquid_chain(chain: OptionChain) -> OptionChain:
    """The same chain with wide spreads and almost no open interest."""
    wide = tuple(
        c.model_copy(
            update={
                "open_interest": 3,
                "volume": 0,
                "quote": c.quote.model_copy(
                    update={"ask": round(c.quote.ask * 2.5, 2), "bid_size": 1, "ask_size": 1}
                )
                if c.quote
                else None,
            }
        )
        for c in chain.contracts
    )
    return chain.model_copy(update={"contracts": wide})


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


@pytest.fixture
def volatility_state() -> VolatilityState:
    return VolatilityState(
        symbol="TEST",
        asof=ASOF,
        realized_volatility=0.30,
        realized_by_lookback={20: 0.30, 60: 0.32},
        implied_volatility=0.28,
        expected_move_pct=0.06,
        expected_move_abs=6.0,
        term_structure_slope=0.01,
        term_structure_state="flat",
        skew_25d=0.03,
        skew_state="put_skew",
    )


@pytest.fixture
def regime_state() -> RegimeState:
    return RegimeState(
        symbol="TEST",
        asof=ASOF,
        trend=TrendState.NEUTRAL,
        volatility=VolatilityRegime.NORMAL,
        event=EventRegime.NORMAL,
        market_condition=MarketCondition.TRANSITIONAL,
        confidence=0.75,
    )


@pytest.fixture
def portfolio_state() -> PortfolioState:
    return PortfolioState(
        asof=ASOF,
        equity=100_000.0,
        cash=100_000.0,
        peak_equity=100_000.0,
        start_of_day_equity=100_000.0,
    )


@pytest.fixture
def market_state(chain, volatility_state, regime_state, portfolio_state, bars):
    from imperalx.data.schemas import MarketState

    return MarketState(
        symbol="TEST",
        asof=ASOF,
        underlying_price=SPOT,
        regime=regime_state,
        volatility=volatility_state,
        chain=chain,
        bars=tuple(bars[-60:]),
        portfolio=portfolio_state,
        sector="technology",
    )


@pytest.fixture
def event() -> EventData:
    return EventData(
        symbol="TEST",
        event_type=EventType.EARNINGS,
        event_timestamp=datetime(2025, 4, 3, 16, 15, tzinfo=UTC),
        importance=0.85,
        source="test",
        confirmed=True,
    )


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def make_leg(
    strike: float,
    right: OptionRight,
    side: OrderSide,
    price: float,
    quantity: int = 1,
    expiration: date = EXPIRATION,
    delta: float | None = 0.5,
) -> OptionLeg:
    code = "C" if right is OptionRight.CALL else "P"
    return OptionLeg(
        symbol=f"TEST{expiration:%y%m%d}{code}{int(strike * 1000):08d}",
        underlying="TEST",
        expiration=expiration,
        strike=strike,
        right=right,
        side=side,
        quantity=quantity,
        position_intent=PositionIntent.BUY_TO_OPEN
        if side is OrderSide.BUY
        else PositionIntent.SELL_TO_OPEN,
        entry_price=price,
        mid_price=price,
        delta=delta,
        vega=0.12,
        theta=-0.05,
        implied_volatility=0.28,
    )


@pytest.fixture
def vertical_candidate(regime_state) -> StrategyCandidate:
    """A 100/105 bull call spread: 1.00 debit, 4.00 max profit, 4:1 reward."""
    legs = [
        make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.00, delta=0.55),
        make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 2.00, delta=0.32),
    ]
    return build_candidate(
        strategy="bull_call_spread",
        symbol="TEST",
        asof=ASOF,
        expiration=EXPIRATION,
        direction="bullish",
        legs=legs,
        spot=SPOT,
        regime=regime_state,
        expected_edge=0.004,
        liquidity_score=0.85,
        regime_fit_score=0.80,
        transaction_cost_score=0.90,
        score=0.75,
        confidence=0.70,
        implied_volatility=0.28,
        realized_volatility=0.30,
    )


@pytest.fixture
def straddle_candidate(regime_state) -> StrategyCandidate:
    """A 100-strike straddle: 6.00 debit, uncapped profit."""
    legs = [
        make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.20, delta=0.53),
        make_leg(100.0, OptionRight.PUT, OrderSide.BUY, 2.80, delta=-0.47),
    ]
    return build_candidate(
        strategy="long_straddle",
        symbol="TEST",
        asof=ASOF,
        expiration=EXPIRATION,
        direction="volatility_long",
        legs=legs,
        spot=SPOT,
        regime=regime_state,
        expected_edge=0.006,
        liquidity_score=0.80,
        regime_fit_score=0.85,
        transaction_cost_score=0.88,
        score=0.78,
        confidence=0.68,
        implied_volatility=0.28,
        realized_volatility=0.32,
    )


@pytest.fixture
def chain_vertical_candidate(chain, regime_state) -> StrategyCandidate:
    """A bull call spread built from the *fixture chain's own contracts*.

    Needed wherever a test crosses the execution layer: the simulator fills
    against the chain, so a candidate whose legs were invented independently
    would price inconsistently and rest instead of filling.
    """
    from imperalx.config import CostConfig
    from imperalx.options.quotes import estimate_fill

    costs = CostConfig()
    long_c = next(c for c in chain.calls(EXPIRATION) if c.strike == 100.0)
    short_c = next(c for c in chain.calls(EXPIRATION) if c.strike == 105.0)
    legs = [
        OptionLeg.from_contract(
            long_c, OrderSide.BUY, 1, estimate_fill(long_c.quote, OrderSide.BUY, costs).price
        ),
        OptionLeg.from_contract(
            short_c, OrderSide.SELL, 1, estimate_fill(short_c.quote, OrderSide.SELL, costs).price
        ),
    ]
    return build_candidate(
        strategy="bull_call_spread",
        symbol="TEST",
        asof=ASOF,
        expiration=EXPIRATION,
        direction="bullish",
        legs=legs,
        spot=SPOT,
        regime=regime_state,
        expected_edge=0.004,
        liquidity_score=0.85,
        regime_fit_score=0.80,
        transaction_cost_score=0.90,
        score=0.75,
        confidence=0.70,
        implied_volatility=0.28,
        realized_volatility=0.30,
    )


@pytest.fixture
def naked_candidate(regime_state) -> StrategyCandidate:
    """A naked short put — must be vetoed everywhere it appears."""
    legs = [make_leg(95.0, OptionRight.PUT, OrderSide.SELL, 2.00, delta=-0.30)]
    return build_candidate(
        strategy="naked_put_for_testing",
        symbol="TEST",
        asof=ASOF,
        expiration=EXPIRATION,
        direction="bullish",
        legs=legs,
        spot=SPOT,
        regime=regime_state,
        expected_edge=0.010,
        liquidity_score=0.95,
        regime_fit_score=0.90,
        transaction_cost_score=0.95,
        score=0.95,
        confidence=0.95,
    )
