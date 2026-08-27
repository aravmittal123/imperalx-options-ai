"""Typed, layered configuration for ImperalX.

Design rules enforced here (Principle 5 — *everything must be configurable*):

* No module outside this file may hard-code a threshold, weight or limit.
* Configuration is layered:  ``configs/default.yaml``  ->  ``configs/<env>.yaml``
  ->  ``configs/risk.yaml`` + ``configs/strategies.yaml``  ->  environment
  variables.  Later layers win, and dicts are deep-merged rather than replaced.
* Every layer is validated into a Pydantic model, so a typo in a YAML key is a
  startup error and not a silent default.

Secrets live only in the environment (``Secrets``); they are never written into
the ``AppConfig`` tree, never logged, and never serialised into the audit log.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from imperalx.errors import ConfigurationError, UnsafeModeError

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
CONFIG_DIR = Path(os.environ.get("IMPERALX_CONFIG_DIR", REPO_ROOT / "configs"))

ExecutionMode = Literal["paper", "backtest"]
ExecutionProviderName = Literal["alpaca_api", "alpaca_mcp", "alpaca_cli", "simulator"]


class _Base(BaseModel):
    """Strict base model: unknown keys are configuration errors, not noise."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


class RuntimeConfig(_Base):
    timezone: str = "America/New_York"
    data_dir: Path = Path("./data")
    artifact_dir: Path = Path("./artifacts")
    cache_dir: Path = Path("./data/cache")
    feature_store: Path = Path("./data/feature_store.duckdb")


class LoggingConfig(_Base):
    level: str = "INFO"
    format: Literal["console", "json"] = "console"
    audit_log: Path = Path("./artifacts/audit.jsonl")
    redact_keys: tuple[str, ...] = ("api_key", "secret_key", "secret", "token", "password")


class UniverseConfig(_Base):
    symbols: tuple[str, ...] = ("SPY",)
    min_underlying_price: float = 20.0
    max_underlying_price: float = 2000.0


class DataConfig(_Base):
    provider: Literal["fixture", "alpaca"] = "fixture"
    bar_timeframe: str = "1Day"
    bar_lookback_days: int = 400
    quote_staleness_seconds: int = 900
    cache_enabled: bool = True
    cache_ttl_seconds: int = 900


class EventsConfig(_Base):
    enabled_detectors: tuple[str, ...] = ("earnings", "macro")
    window_days_before: int = 7
    window_days_after: int = 2
    min_importance: float = 0.30


class RealizedVolConfig(_Base):
    estimator: Literal["close_to_close", "parkinson", "garman_klass", "ewma"] = "close_to_close"
    lookbacks: tuple[int, ...] = (10, 20, 30, 60)
    primary_lookback: int = 20
    annualization_factor: int = 252
    ewma_lambda: float = 0.94


class ImpliedVolConfig(_Base):
    atm_moneyness_band: float = 0.05
    min_contracts_for_reading: int = 2
    risk_free_rate: float = 0.043
    dividend_yield: float = 0.0
    solver_tolerance: float = 1e-6
    solver_max_iterations: int = 100


class ExpectedMoveConfig(_Base):
    method: Literal["atm_straddle", "iv_scaled", "max"] = "atm_straddle"
    straddle_multiplier: float = 0.85


class TermStructureConfig(_Base):
    near_dte_max: int = 30
    far_dte_min: int = 45
    contango_threshold: float = 0.02


class SkewConfig(_Base):
    delta_wings: float = 0.25
    strike_band: float = 0.10


class VolatilityConfig(_Base):
    realized: RealizedVolConfig = RealizedVolConfig()
    implied: ImpliedVolConfig = ImpliedVolConfig()
    expected_move: ExpectedMoveConfig = ExpectedMoveConfig()
    term_structure: TermStructureConfig = TermStructureConfig()
    skew: SkewConfig = SkewConfig()


class ExpirationConfig(_Base):
    min_dte: int = 7
    max_dte: int = 60
    prefer_dte: int = 30
    require_expiry_after_event: bool = True


class StrikeConfig(_Base):
    max_strikes_per_side: int = 25
    moneyness_band: float = 0.25


class LiquidityWeights(_Base):
    spread: float = 0.45
    open_interest: float = 0.25
    volume: float = 0.20
    depth: float = 0.10

    @model_validator(mode="after")
    def _sums_to_one(self) -> LiquidityWeights:
        total = self.spread + self.open_interest + self.volume + self.depth
        if abs(total - 1.0) > 1e-6:
            raise ConfigurationError(f"options.liquidity.weights must sum to 1.0, got {total:.4f}")
        return self


class LiquidityConfig(_Base):
    min_open_interest: int = 100
    min_volume: int = 10
    max_spread_pct: float = 0.10
    max_spread_abs: float = 0.50
    min_bid: float = 0.05
    weights: LiquidityWeights = LiquidityWeights()


class OptionsConfig(_Base):
    expirations: ExpirationConfig = ExpirationConfig()
    strikes: StrikeConfig = StrikeConfig()
    liquidity: LiquidityConfig = LiquidityConfig()


class TrendRegimeConfig(_Base):
    fast_ma: int = 20
    slow_ma: int = 50
    slope_lookback: int = 10
    neutral_band: float = 0.35


class VolRegimeConfig(_Base):
    lookback_days: int = 252
    low_percentile: float = 0.30
    high_percentile: float = 0.70


class MarketConditionConfig(_Base):
    adx_lookback: int = 14
    trending_threshold: float = 22.0
    range_threshold: float = 16.0
    efficiency_lookback: int = 20


class RegimeConfig(_Base):
    classifier: str = "deterministic"
    trend: TrendRegimeConfig = TrendRegimeConfig()
    volatility: VolRegimeConfig = VolRegimeConfig()
    market_condition: MarketConditionConfig = MarketConditionConfig()


class StrategyRuntimeConfig(_Base):
    max_candidates_per_strategy: int = 6
    max_total_candidates: int = 30
    contract_multiplier: int = 100


class ScoringWeights(_Base):
    expected_edge: float = 0.30
    regime_fit: float = 0.20
    historical_performance: float = 0.15
    liquidity: float = 0.10
    transaction_cost: float = 0.10
    risk_efficiency: float = 0.15

    def as_dict(self) -> dict[str, float]:
        return self.model_dump()

    @model_validator(mode="after")
    def _sums_to_one(self) -> ScoringWeights:
        total = sum(self.model_dump().values())
        if abs(total - 1.0) > 1e-6:
            raise ConfigurationError(f"scoring.weights must sum to 1.0, got {total:.4f}")
        return self


class ScoringConfig(_Base):
    weights: ScoringWeights = ScoringWeights()
    min_strategy_score: float = 0.65
    min_confidence: float = 0.55
    historical_prior_weight: float = 20.0
    historical_prior_mean: float = 0.50


class CostConfig(_Base):
    commission_per_contract: float = 0.65
    regulatory_fee_per_contract: float = 0.03
    slippage_spread_fraction: float = 0.5
    illiquidity_penalty_ticks: float = 1.0
    tick_size: float = 0.01


class BacktestConfig(_Base):
    start: str | None = None
    end: str | None = None
    initial_equity: float = 100_000.0
    entry_time: str = "close"
    hold_days: int = 5
    exit_rule: Literal["fixed_days", "expiry", "target_or_stop"] = "fixed_days"
    profit_target_pct: float = 0.60
    stop_loss_pct: float = 0.50
    max_concurrent_positions: int = 5
    out_of_sample_split: float = 0.30
    warmup_days: int = 60


class ExecutionConfig(_Base):
    mode: ExecutionMode = "paper"
    provider: ExecutionProviderName = "simulator"
    order_type: Literal["limit", "market"] = "limit"
    limit_price_rule: Literal["mid", "mid_plus_edge", "marketable"] = "mid_plus_edge"
    limit_edge_ticks: int = 2
    time_in_force: str = "day"
    max_legs: int = 4
    poll_interval_seconds: int = 5
    poll_timeout_seconds: int = 60
    reconcile_on_start: bool = True
    dry_run: bool = False


class LLMConfig(_Base):
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1200
    timeout_seconds: int = 45
    forbidden_output_fields: tuple[str, ...] = (
        "max_loss",
        "max_profit",
        "break_even",
        "greeks",
        "quotes",
        "position_size",
        "risk_approved",
    )


# ---- Risk ------------------------------------------------------------------


class DrawdownRung(_Base):
    threshold: float
    size_multiplier: float
    label: str = ""


class RiskLiquidityConfig(_Base):
    min_liquidity_score: float = 0.45
    max_spread_pct: float = 0.10
    min_open_interest: int = 100
    min_volume: int = 10
    min_bid: float = 0.05
    max_size_vs_open_interest: float = 0.02


class RiskQualityConfig(_Base):
    min_strategy_score: float = 0.65
    min_confidence: float = 0.55
    min_expected_edge: float = 0.0
    max_cost_to_max_profit: float = 0.80
    require_defined_risk: bool = True


class RiskStructuralConfig(_Base):
    max_legs: int = 4
    allow_naked_short_options: bool = False
    require_expiry_after_event: bool = True
    min_dte: int = 5
    max_dte: int = 75


class RiskSizingConfig(_Base):
    method: Literal["risk_budget", "fixed_contracts", "kelly_fraction"] = "risk_budget"
    kelly_fraction_cap: float = 0.25
    round_down: bool = True


class RiskConfig(_Base):
    max_risk_per_trade: float = 0.01
    max_notional_per_trade: float = 0.05
    min_contracts: int = 1
    max_contracts_per_trade: int = 20

    max_portfolio_exposure: float = 0.20
    max_open_positions: int = 8
    max_positions_per_symbol: int = 1
    max_positions_per_strategy: int = 3
    max_positions_per_event: int = 2
    max_positions_per_sector: int = 3
    max_correlated_exposure: float = 0.12

    max_drawdown: float = 0.10
    drawdown_ladder: tuple[DrawdownRung, ...] = ()
    daily_loss_limit: float = 0.03

    liquidity: RiskLiquidityConfig = RiskLiquidityConfig()
    quality: RiskQualityConfig = RiskQualityConfig()
    structural: RiskStructuralConfig = RiskStructuralConfig()
    sizing: RiskSizingConfig = RiskSizingConfig()

    @model_validator(mode="after")
    def _ladder_is_monotonic(self) -> RiskConfig:
        rungs = self.drawdown_ladder
        thresholds = [r.threshold for r in rungs]
        if thresholds != sorted(thresholds):
            raise ConfigurationError("risk.drawdown_ladder thresholds must be ascending")
        multipliers = [r.size_multiplier for r in rungs]
        if multipliers != sorted(multipliers, reverse=True):
            raise ConfigurationError("risk.drawdown_ladder size_multipliers must be non-increasing")
        return self


# ---- Strategy registry -----------------------------------------------------


class StrategyRegimeFilter(_Base):
    volatility: tuple[str, ...] = ()
    trend: tuple[str, ...] = ()
    market_condition: tuple[str, ...] = ()
    event: tuple[str, ...] = ()


class StrategySpec(BaseModel):
    """One entry from ``configs/strategies.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    module: str
    class_: str = Field(alias="class")
    thesis: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    regimes: StrategyRegimeFilter = StrategyRegimeFilter()


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------


class AppConfig(_Base):
    env: str = "default"
    runtime: RuntimeConfig = RuntimeConfig()
    logging: LoggingConfig = LoggingConfig()
    universe: UniverseConfig = UniverseConfig()
    data: DataConfig = DataConfig()
    events: EventsConfig = EventsConfig()
    volatility: VolatilityConfig = VolatilityConfig()
    options: OptionsConfig = OptionsConfig()
    regime: RegimeConfig = RegimeConfig()
    strategies_runtime: StrategyRuntimeConfig = Field(
        default=StrategyRuntimeConfig(), alias="strategies"
    )
    scoring: ScoringConfig = ScoringConfig()
    costs: CostConfig = CostConfig()
    backtest: BacktestConfig = BacktestConfig()
    execution: ExecutionConfig = ExecutionConfig()
    llm: LLMConfig = LLMConfig()

    risk: RiskConfig = RiskConfig()
    strategy_specs: dict[str, StrategySpec] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    def enabled_strategies(self) -> dict[str, StrategySpec]:
        return {k: v for k, v in self.strategy_specs.items() if v.enabled}


# ---------------------------------------------------------------------------
# Secrets / environment
# ---------------------------------------------------------------------------


class Secrets(BaseSettings):
    """Environment-only values. Never merged into :class:`AppConfig`, never logged."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    alpaca_api_key: str | None = None
    alpaca_secret_key: str | None = None
    alpaca_paper: bool = True
    alpaca_base_url: str = "https://paper-api.alpaca.markets"
    alpaca_data_url: str = "https://data.alpaca.markets"
    alpaca_cli_path: str = "alpaca"
    alpaca_mcp_command: str = "alpaca-mcp-server"

    # ---- LLM providers ------------------------------------------------------

    llm_provider: str = "openai"
    llm_disabled: bool = False

    # OpenAI
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    # NVIDIA Nemotron
    nvidia_api_key: str | None = None
    nvidia_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    imperalx_env: str = "paper"
    log_level: str = "INFO"

    # ---- helpers ----
    @property
    def has_alpaca(self) -> bool:
        return bool(self.alpaca_api_key and self.alpaca_secret_key)

    @property
    def has_llm(self) -> bool:
        """Return whether the configured LLM provider has credentials."""
        if self.llm_disabled:
            return False

        if self.llm_provider == "nvidia":
            return bool(self.nvidia_api_key)

        if self.llm_provider == "openai":
            return bool(self.openai_api_key)

        return False

    def masked(self) -> dict[str, str]:
        """Safe-to-print view used by ``imperalx doctor``."""

        def mask(v: str | None) -> str:
            if not v:
                return "<unset>"
            return f"{v[:4]}…{v[-4:]}" if len(v) > 10 else "<set>"

        return {
            "alpaca_api_key": mask(self.alpaca_api_key),
            "alpaca_secret_key": mask(self.alpaca_secret_key),

            "llm_provider": self.llm_provider,
            "openai_api_key": mask(self.openai_api_key),

            "nvidia_api_key": mask(self.nvidia_api_key),
            "nvidia_base_url": self.nvidia_base_url,
            "nvidia_model": self.nvidia_model,

            "alpaca_paper": str(self.alpaca_paper),
            "alpaca_base_url": self.alpaca_base_url,
        }


# ---------------------------------------------------------------------------
# Loading / merging
# ---------------------------------------------------------------------------


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise ConfigurationError(f"config file {path} must contain a mapping at the top level")
    return loaded


_ENV_OVERRIDES: dict[str, tuple[str, ...]] = {
    "MAX_RISK_PER_TRADE": ("risk", "max_risk_per_trade"),
    "MAX_PORTFOLIO_EXPOSURE": ("risk", "max_portfolio_exposure"),
    "MAX_DRAWDOWN": ("risk", "max_drawdown"),
    "MIN_STRATEGY_SCORE": ("scoring", "min_strategy_score"),
    
    "EXECUTION_MODE": ("execution", "mode"),
    "EXECUTION_PROVIDER": ("execution", "provider"),
    
    "LLM_PROVIDER": ("llm", "provider"),
    "LLM_MODEL": ("llm", "model"),
    
    "LOG_LEVEL": ("logging", "level"),
    "LOG_FORMAT": ("logging", "format"),
    
    "DATA_DIR": ("runtime", "data_dir"),
    "ARTIFACT_DIR": ("runtime", "artifact_dir"),
    # Pointing a run at a different store or log is a legitimate operational
    # need — a scratch run, a second session, a test — and should not require
    # editing a tracked config file to do it.
    
    "FEATURE_STORE": ("runtime", "feature_store"),
    "AUDIT_LOG": ("logging", "audit_log"),
}


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(raw)
    for env_key, path in _ENV_OVERRIDES.items():
        value = os.environ.get(env_key)
        if value is None or value == "":
            continue
        cursor: dict[str, Any] = out
        for part in path[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[path[-1]] = _coerce(value)
    return out


def _coerce(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if "." in value or "e" in lowered:
            return float(value)
        return int(value)
    except ValueError:
        return value


def load_config(
    env: str | None = None,
    *,
    config_dir: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> AppConfig:
    """Build the validated :class:`AppConfig` for ``env``.

    Layer order (later wins):
      ``default.yaml`` -> ``<env>.yaml`` -> ``risk.yaml`` -> ``strategies.yaml``
      -> environment variables -> explicit ``overrides``.
    """

    directory = config_dir or CONFIG_DIR
    env_name = env or os.environ.get("IMPERALX_ENV", "default")

    raw = _read_yaml(directory / "default.yaml")

    env_file = directory / f"{env_name}.yaml"
    if env_name != "default":
        if not env_file.exists():
            raise ConfigurationError(
                f"unknown environment '{env_name}': expected {env_file} to exist"
            )
        raw = _deep_merge(raw, _read_yaml(env_file))

    for extra in ("risk.yaml", "strategies.yaml"):
        path = directory / extra
        if path.exists():
            raw = _deep_merge(raw, _read_yaml(path))

    raw = _apply_env_overrides(raw)
    if overrides:
        raw = _deep_merge(raw, overrides)

    strategy_specs = raw.pop("strategies", None)
    # `strategies:` is used by BOTH default.yaml (runtime knobs) and
    # strategies.yaml (the registry).  Disambiguate by shape.
    runtime_block: dict[str, Any] = {}
    registry_block: dict[str, Any] = {}
    if isinstance(strategy_specs, dict):
        for key, value in strategy_specs.items():
            if isinstance(value, dict) and "module" in value:
                registry_block[key] = value
            else:
                runtime_block[key] = value

    raw["strategies"] = runtime_block
    raw["strategy_specs"] = registry_block

    try:
        return AppConfig.model_validate(raw)
    except ConfigurationError:
        raise
    except Exception as exc:  # pragma: no cover - re-raised with context
        raise ConfigurationError(f"invalid configuration for env '{env_name}': {exc}") from exc


@lru_cache(maxsize=8)
def get_config(env: str | None = None) -> AppConfig:
    """Cached accessor. Tests should call :func:`load_config` directly."""
    return load_config(env)


def get_secrets() -> Secrets:
    return Secrets()


# ---------------------------------------------------------------------------
# Hard safety layer  (spec §8)
# ---------------------------------------------------------------------------

#: The only way to bypass paper enforcement, and it is deliberately ugly.
LIVE_OVERRIDE_ENV = "IMPERALX_I_UNDERSTAND_THIS_IS_NOT_PAPER"
_LIVE_TOKEN = "yes-really-and-this-project-does-not-support-it"

_PAPER_HOSTS = ("paper-api.alpaca.markets",)


def enforce_paper_mode(config: AppConfig, secrets: Secrets | None = None) -> None:
    """Fail fast unless the process is unambiguously in paper/backtest mode.

    Called from every CLI entry point and from every execution provider's
    constructor.  There is intentionally no UI control that flips this.
    """

    if os.environ.get(LIVE_OVERRIDE_ENV) == _LIVE_TOKEN:  # pragma: no cover - never in tests
        raise UnsafeModeError(
            "Live trading is not implemented in ImperalX and the override does nothing. "
            "Remove the override environment variable."
        )

    if config.execution.mode not in ("paper", "backtest"):
        raise UnsafeModeError(
            f"execution.mode must be 'paper' or 'backtest', got '{config.execution.mode}'"
        )

    sec = secrets or get_secrets()

    if config.execution.mode == "backtest":
        return  # no broker involved

    if not sec.alpaca_paper:
        raise UnsafeModeError("ALPACA_PAPER must be true. This project is paper-only.")

    if config.execution.provider in ("alpaca_api", "alpaca_mcp", "alpaca_cli"):
        host = sec.alpaca_base_url.split("//")[-1].split("/")[0]
        if host not in _PAPER_HOSTS:
            raise UnsafeModeError(
                f"ALPACA_BASE_URL host '{host}' is not a known paper endpoint. "
                f"Expected one of {_PAPER_HOSTS}."
            )


__all__ = [
    "CONFIG_DIR",
    "REPO_ROOT",
    "AppConfig",
    "RiskConfig",
    "ScoringConfig",
    "Secrets",
    "StrategySpec",
    "enforce_paper_mode",
    "get_config",
    "get_secrets",
    "load_config",
]
