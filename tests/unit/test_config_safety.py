"""Configuration and paper-mode safety tests (spec §5, §8).

Two properties are checked here, and both are load-bearing for the whole project:

**Everything is configurable.** Thresholds come from YAML and environment
variables, and changing them changes behaviour with no code edit.

**Paper mode cannot be turned off.** There is no configuration, environment
variable or override that produces a live-trading path — including the
deliberately ugly "override" variable, which raises rather than enabling
anything.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from imperalx.config import (
    CONFIG_DIR,
    LIVE_OVERRIDE_ENV,
    AppConfig,
    Secrets,
    enforce_paper_mode,
    load_config,
)
from imperalx.errors import ConfigurationError, UnsafeModeError


class TestConfigLoading:
    def test_every_shipped_environment_loads(self) -> None:
        for env in ("default", "paper", "backtest"):
            assert load_config(env).env == env

    def test_unknown_environment_raises(self) -> None:
        with pytest.raises(ConfigurationError, match="unknown environment"):
            load_config("does_not_exist")

    def test_layers_deep_merge_rather_than_replace(self) -> None:
        """`backtest.yaml` overrides some data keys; the rest must survive."""
        default = load_config("default")
        backtest = load_config("backtest")
        assert backtest.data.provider == "fixture"
        assert backtest.data.bar_lookback_days == default.data.bar_lookback_days

    def test_strategy_registry_is_separated_from_runtime_knobs(self) -> None:
        """Both blocks are called `strategies:` in YAML; they must not collide."""
        config = load_config("backtest")
        assert config.strategies_runtime.contract_multiplier == 100
        assert "long_straddle" in config.strategy_specs
        assert config.strategy_specs["long_straddle"].module.startswith("imperalx.strategies")

    def test_unknown_keys_are_rejected(self, tmp_path: Path) -> None:
        """A typo in a config key must be a startup error, not a silent default."""
        (tmp_path / "default.yaml").write_text(
            yaml.safe_dump({"env": "t", "risk": {"max_risk_per_trade": 0.01, "typo_key": 1}}),
            encoding="utf-8",
        )
        with pytest.raises(ConfigurationError):
            load_config("default", config_dir=tmp_path)

    def test_scoring_weights_must_sum_to_one(self) -> None:
        with pytest.raises(ConfigurationError, match="sum to 1.0"):
            load_config("backtest", overrides={"scoring": {"weights": {"expected_edge": 0.9}}})

    def test_drawdown_ladder_must_be_monotone(self) -> None:
        with pytest.raises(ConfigurationError, match="ascending"):
            load_config(
                "backtest",
                overrides={
                    "risk": {
                        "drawdown_ladder": [
                            {"threshold": 0.10, "size_multiplier": 0.5},
                            {"threshold": 0.04, "size_multiplier": 0.75},
                        ]
                    }
                },
            )

    def test_config_is_frozen(self) -> None:
        config = load_config("backtest")
        with pytest.raises(Exception):  # noqa: B017 - pydantic frozen error
            config.risk.max_drawdown = 0.5

    def test_overrides_win_over_files(self) -> None:
        config = load_config("backtest", overrides={"risk": {"max_drawdown": 0.42}})
        assert config.risk.max_drawdown == 0.42

    def test_environment_variables_override_files(self, monkeypatch) -> None:
        monkeypatch.setenv("MAX_RISK_PER_TRADE", "0.025")
        monkeypatch.setenv("MIN_STRATEGY_SCORE", "0.8")
        config = load_config("backtest")
        assert config.risk.max_risk_per_trade == 0.025
        assert config.scoring.min_strategy_score == 0.8

    def test_no_threshold_is_hard_coded_in_the_risk_engine(self) -> None:
        """Every limit the engine reports must trace back to configuration."""
        from imperalx.risk.engine import RiskEngine

        strict = load_config(
            "backtest",
            overrides={
                "risk": {
                    "max_risk_per_trade": 0.005,
                    "max_portfolio_exposure": 0.11,
                    "max_drawdown": 0.07,
                    "max_open_positions": 3,
                }
            },
        )
        limits = RiskEngine(strict).describe_limits()
        assert limits["per_trade"]["max_risk_per_trade"] == 0.005
        assert limits["portfolio"]["max_portfolio_exposure"] == 0.11
        assert limits["drawdown"]["max_drawdown"] == 0.07
        assert limits["portfolio"]["max_open_positions"] == 3


class TestPaperModeEnforcement:
    def test_paper_mode_passes_with_a_paper_endpoint(self, secrets: Secrets) -> None:
        enforce_paper_mode(load_config("paper"), secrets)  # must not raise

    def test_backtest_mode_needs_no_broker(self) -> None:
        enforce_paper_mode(load_config("backtest"), Secrets(alpaca_paper=False))

    def test_alpaca_paper_false_is_fatal(self) -> None:
        with pytest.raises(UnsafeModeError, match="ALPACA_PAPER"):
            enforce_paper_mode(load_config("paper"), Secrets(alpaca_paper=False))

    def test_non_paper_base_url_is_fatal(self) -> None:
        live = Secrets(alpaca_paper=True, alpaca_base_url="https://api.alpaca.markets")
        with pytest.raises(UnsafeModeError, match="not a known paper endpoint"):
            enforce_paper_mode(load_config("paper"), live)

    def test_execution_mode_live_is_rejected_by_the_schema(self) -> None:
        """`live` is not even a valid value — the type system refuses it."""
        with pytest.raises(ConfigurationError):
            load_config("paper", overrides={"execution": {"mode": "live"}})

    def test_the_override_variable_does_not_enable_live_trading(self, monkeypatch) -> None:
        """The 'override' exists only to raise. There is no live path to unlock."""
        monkeypatch.setenv(LIVE_OVERRIDE_ENV, "yes-really-and-this-project-does-not-support-it")
        with pytest.raises(UnsafeModeError, match="not implemented"):
            enforce_paper_mode(load_config("paper"), Secrets(alpaca_paper=True))

    def test_execution_providers_enforce_on_construction(self, config: AppConfig) -> None:
        """A provider cannot exist in an unsafe configuration."""
        from imperalx.execution.simulator import PaperSimulatorExecutionProvider

        unsafe = load_config("paper")
        with pytest.raises(UnsafeModeError):
            PaperSimulatorExecutionProvider(unsafe, Secrets(alpaca_paper=False))

        ok = PaperSimulatorExecutionProvider(config, Secrets(alpaca_paper=True))
        assert ok.get_account().paper is True


class TestSecrets:
    def test_masking_never_reveals_a_key(self) -> None:
        secrets = Secrets(
            alpaca_api_key="PKABCDEFGHIJKLMNOP", alpaca_secret_key="sk_supersecretvalue"
        )
        masked = secrets.masked()
        assert "ABCDEFGHIJKLMN" not in str(masked)
        assert "supersecret" not in str(masked)

    def test_has_alpaca_requires_both_halves(self) -> None:
        assert not Secrets(alpaca_api_key="only-one").has_alpaca
        assert Secrets(alpaca_api_key="a", alpaca_secret_key="b").has_alpaca

    def test_llm_disabled_overrides_a_present_key(self) -> None:
        assert not Secrets(openai_api_key="sk-x", llm_disabled=True).has_llm
        assert Secrets(openai_api_key="sk-x", llm_disabled=False).has_llm


class TestLoggingRedaction:
    def test_secrets_are_redacted_in_structured_logs(self) -> None:
        from imperalx.logging import redact

        payload = {"api_key": "PKSECRET", "nested": {"secret_key": "shh"}, "symbol": "SPY"}
        cleaned = redact(payload)
        assert cleaned["api_key"] == "<redacted>"
        assert cleaned["nested"]["secret_key"] == "<redacted>"
        assert cleaned["symbol"] == "SPY"

    def test_audit_log_redacts_and_appends(self, tmp_path: Path) -> None:
        from imperalx.logging import AuditLog

        audit = AuditLog(tmp_path / "audit.jsonl")
        audit.record("test", api_key="PKSECRET", symbol="SPY")
        audit.record("test2", value=1)
        entries = audit.read_all()
        assert len(entries) == 2
        assert entries[0]["api_key"] == "<redacted>"
        assert entries[0]["seq"] == 1 and entries[1]["seq"] == 2
        assert entries[0]["run_id"] == entries[1]["run_id"]


def test_env_example_documents_every_consumed_variable() -> None:
    """A variable the code reads but `.env.example` omits is a trap for a new
    teammate: it works on the author's machine and nowhere else."""
    example = (CONFIG_DIR.parent / ".env.example").read_text(encoding="utf-8")
    consumed = [
        "ALPACA_API_KEY",
        "ALPACA_SECRET_KEY",
        "ALPACA_PAPER",
        "ALPACA_BASE_URL",
        "OPENAI_API_KEY",
        "EXECUTION_MODE",
        "EXECUTION_PROVIDER",
        "MAX_RISK_PER_TRADE",
        "MAX_PORTFOLIO_EXPOSURE",
        "MAX_DRAWDOWN",
        "MIN_STRATEGY_SCORE",
        "LOG_LEVEL",
    ]
    missing = [name for name in consumed if name not in example]
    assert not missing, f".env.example is missing: {missing}"


def test_gitignore_blocks_secrets() -> None:
    ignored = (CONFIG_DIR.parent / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "secrets/", "credentials/"):
        assert pattern in ignored, f".gitignore must exclude {pattern}"
    assert "!.env.example" in ignored, "the template itself must stay committed"


def test_no_real_env_file_is_committed() -> None:
    assert not (CONFIG_DIR.parent / ".env").exists() or os.environ.get("CI") is None
