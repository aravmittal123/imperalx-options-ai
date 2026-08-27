"""The strategy-plugin contract (spec §9).

Adding a strategy means writing one module that implements this interface and
adding an entry to ``configs/strategies.yaml``.  It must require **no** change
to the risk engine, execution layer, dashboard, agent graph or data interfaces
(spec §41) — the plugin never sees any of them.

The division of labour is deliberate:

* the plugin decides **which structures make sense here** and builds real legs
  from real quotes;
* :mod:`imperalx.strategies.models` computes every payoff number;
* :mod:`imperalx.scoring` combines the plugin's edge estimate with liquidity,
  history and cost into one comparable score;
* :mod:`imperalx.risk` decides whether any of it may trade.

A plugin that returns ``[]`` is making a real statement — "nothing here for me
right now" — and that is a first-class outcome, not a failure (Principle 4).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from imperalx.config import AppConfig, StrategySpec
from imperalx.data.schemas import MarketState, OrderSide
from imperalx.errors import StrategyError
from imperalx.logging import get_logger
from imperalx.options.chain import ChainView
from imperalx.options.quotes import estimate_fill, fees_for
from imperalx.strategies.models import Direction, OptionLeg, StrategyCandidate

log = get_logger("strategies.base")


class StrategyContext:
    """Everything a plugin is allowed to see.

    Narrow on purpose: no execution provider, no portfolio mutation, no risk
    engine.  A plugin cannot place a trade even if it wanted to.
    """

    __slots__ = ("config", "market_state", "chain_view", "params", "spec")

    def __init__(
        self,
        config: AppConfig,
        market_state: MarketState,
        chain_view: ChainView,
        spec: StrategySpec,
    ) -> None:
        self.config = config
        self.market_state = market_state
        self.chain_view = chain_view
        self.spec = spec
        self.params: dict[str, Any] = dict(spec.params)

    def param(self, key: str, default: Any = None) -> Any:
        """Read a plugin parameter from ``configs/strategies.yaml``."""
        return self.params.get(key, default)

    def require_param(self, key: str) -> Any:
        if key not in self.params:
            raise StrategyError(
                f"missing required strategy parameter '{key}'", strategy=self.spec.class_
            )
        return self.params[key]

    @property
    def spot(self) -> float:
        return self.market_state.underlying_price

    @property
    def dte(self) -> int:
        return self.chain_view.dte


class Strategy(ABC):
    """Base class for every strategy plugin."""

    #: Overridden by subclasses; must match the registry key.
    key: str = "abstract"
    direction: Direction = "neutral"

    def __init__(self, spec: StrategySpec, config: AppConfig) -> None:
        self.spec = spec
        self.config = config
        self.log = get_logger(f"strategies.{self.key}")

    # ---- required interface --------------------------------------------

    @abstractmethod
    def name(self) -> str:
        """Stable identifier, used as the registry key and in the trade journal."""

    @abstractmethod
    def supports(self, market_state: MarketState) -> bool:
        """Is this strategy applicable to the current market state at all?

        Cheap, side-effect-free filter run before candidate generation.  Should
        consider the regime filter from configuration *and* any hard data
        requirements (a strategy needing IV must say so here, not crash later).
        """

    @abstractmethod
    def generate_candidates(self, context: StrategyContext) -> list[StrategyCandidate]:
        """Build zero or more fully-priced candidates from real contracts."""

    @abstractmethod
    def estimate_payoff(self, candidate: StrategyCandidate) -> dict[str, float]:
        """Strategy-specific payoff characterisation beyond the generic profile."""

    @abstractmethod
    def estimate_risk(self, candidate: StrategyCandidate) -> dict[str, float]:
        """Strategy-specific risk characterisation.

        Advisory only.  The risk engine re-derives everything it gates on; this
        exists so a plugin can surface risks the generic engine would not see
        (assignment risk, pin risk, dividend exposure).
        """

    @abstractmethod
    def score(self, candidate: StrategyCandidate, market_state: MarketState) -> float:
        """The plugin's own ``expected_edge`` estimate for this candidate.

        Signed, in units of *fraction of spot*.  Positive means the plugin
        believes the structure is priced better than fair.  The scorer normalises
        this against other candidates; the plugin should not try to output a
        0..1 score itself.
        """

    # ---- shared helpers -------------------------------------------------

    def regime_allows(self, market_state: MarketState) -> bool:
        """Check the market state against the plugin's configured regime filter.

        An empty list for a dimension means "no constraint on that dimension".
        """
        filt = self.spec.regimes
        regime = market_state.regime
        checks = (
            (filt.volatility, str(regime.volatility)),
            (filt.trend, str(regime.trend)),
            (filt.market_condition, str(regime.market_condition)),
            (filt.event, str(regime.event)),
        )
        return all((not allowed) or (value in allowed) for allowed, value in checks)

    def regime_fit(self, market_state: MarketState) -> float:
        """0..1 fit of this strategy to the current regime.

        A hard filter miss scores 0.  Otherwise the score is the classifier's own
        confidence, so a strategy matched to a regime the classifier is unsure
        about does not get full credit for the match.
        """
        if not self.regime_allows(market_state):
            return 0.0
        return round(0.55 + 0.45 * market_state.regime.confidence, 4)

    def build_leg(
        self,
        contract: Any,
        side: OrderSide,
        quantity: int,
        liquidity_score: float = 1.0,
    ) -> OptionLeg:
        """Build a leg at a realistically estimated fill price.

        Legs are priced at the estimated fill, never at mid, so a candidate's
        ``max_loss`` reflects what entering it would actually cost.
        """
        if contract.quote is None:
            raise StrategyError("cannot build a leg from an unquoted contract", occ=contract.symbol)
        fill = estimate_fill(contract.quote, side, self.config.costs, liquidity_score)
        return OptionLeg.from_contract(contract, side, quantity, fill.price, opening=True)

    def fees_for_structure(self, leg_count: int, contracts: int = 1) -> float:
        """Round-trip fees: open and close, every leg."""
        return 2.0 * fees_for(leg_count * contracts, self.config.costs)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} key={self.key!r}>"


__all__ = ["Strategy", "StrategyContext"]
