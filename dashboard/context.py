"""Everything the pages read from, assembled once per run.

The pages are pure rendering functions taking a :class:`DashboardContext`. All
construction — config loading, the data provider, the feature store, the
pipeline run — happens here, so that a page cannot accidentally become the place
a decision is made.

Note what this context does **not** contain: an execution provider. The
dashboard has no way to reach a broker. That is not an oversight and not a
disabled feature; there is simply no object here that can submit an order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import streamlit as st

from imperalx.config import AppConfig, get_secrets, load_config
from imperalx.data.base import DataProvider, build_provider
from imperalx.data.feature_store import FeatureStore
from imperalx.data.schemas import PortfolioState
from imperalx.errors import ImperalXError
from imperalx.execution.session import EQUITY_HISTORY_KEY
from imperalx.logging import AuditLog, configure_logging
from imperalx.pipeline import PipelineResult, ResearchPipeline

#: Providers whose prices come from a model rather than a market. Every page
#: that shows a number derived from one of these must say so.
SYNTHETIC_PROVIDERS = {"synthetic", "fixture"}


@dataclass
class DashboardContext:
    """One run's worth of state, shared by every page."""

    env: str
    config: AppConfig
    provider: DataProvider
    store: FeatureStore
    pipeline: ResearchPipeline
    symbol: str
    asof: datetime
    equity: float
    result: PipelineResult | None = None
    error: str = ""
    _cache: dict[str, Any] = field(default_factory=dict)

    # ---- provenance -------------------------------------------------------

    @property
    def is_synthetic(self) -> bool:
        return self.provider.name.lower() in SYNTHETIC_PROVIDERS

    @property
    def outcome(self) -> str:
        return self.result.outcome if self.result is not None else "error"

    # ---- persisted session state -----------------------------------------
    #
    # Read through a small cache: Streamlit re-runs the whole script on every
    # widget interaction, and three pages asking for the trade journal should
    # not be three queries.

    def trades(self) -> list[dict[str, Any]]:
        if "trades" not in self._cache:
            self._cache["trades"] = self.store.all_trades()
        return list(self._cache["trades"])

    def closed_trades(self) -> list[dict[str, Any]]:
        return [t for t in self.trades() if t.get("pnl") is not None]

    def open_positions(self) -> list[dict[str, Any]]:
        if "positions" not in self._cache:
            self._cache["positions"] = self.store.load_positions()
        return list(self._cache["positions"])

    def equity_history(self) -> list[dict[str, Any]]:
        """Persisted equity observations from the paper session, oldest first."""
        if "equity" not in self._cache:
            raw = self.store.get_state(EQUITY_HISTORY_KEY, []) or []
            self._cache["equity"] = [p for p in raw if isinstance(p, dict) and "equity" in p]
        return list(self._cache["equity"])

    def session_state(self) -> dict[str, Any]:
        return {
            "session_id": self.store.get_state("session_id"),
            "last_cycle": self.store.get_state("last_cycle"),
            "peak_equity": self.store.get_state("peak_equity"),
        }


@st.cache_resource(show_spinner=False)
def bootstrap(env: str) -> tuple[AppConfig, DataProvider, FeatureStore, ResearchPipeline]:
    """Build the long-lived objects once per environment."""
    configure_logging("WARNING", force=True)
    config = load_config(env)
    provider = build_provider(config, get_secrets())
    store = FeatureStore(config.runtime.feature_store)
    audit = AuditLog(config.logging.audit_log)
    pipeline = ResearchPipeline(config, provider, feature_store=store, audit=audit)
    return config, provider, store, pipeline


def build_context(env: str, symbol: str, asof: datetime, equity: float) -> DashboardContext:
    """Assemble the context and run the pipeline once.

    A pipeline failure is captured, not raised: a broken symbol should grey out
    one page, not take down the whole dashboard.
    """
    config, provider, store, pipeline = bootstrap(env)
    ctx = DashboardContext(
        env=env,
        config=config,
        provider=provider,
        store=store,
        pipeline=pipeline,
        symbol=symbol,
        asof=asof,
        equity=equity,
    )
    portfolio = PortfolioState(
        asof=asof, equity=equity, cash=equity, peak_equity=equity, start_of_day_equity=equity
    )
    try:
        ctx.result = pipeline.run(symbol, asof, portfolio)
    except ImperalXError as exc:
        ctx.error = str(exc)
    return ctx


__all__ = ["DashboardContext", "bootstrap", "build_context"]
