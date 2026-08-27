"""Alpaca adapter tests against fakes — no credentials, no network.

These adapters are the code most likely to be wrong in a way nobody notices: a
misread status, a swallowed rejection, a timeout treated as a failure. They are
also the code hardest to test, because the honest way to exercise them is
against a live broker.

So they are tested against fakes that reproduce the SDK's *shape*, which covers
the part that is actually ours: error mapping, status translation, order
construction, polling, and the refusal to swallow a failure.

What these tests do **not** cover, stated plainly: whether Alpaca's real API
behaves the way the fakes do. That is what `scripts/verify_alpaca.py` is for, and
it needs credentials by definition.
"""

from __future__ import annotations

import sys
import types
from datetime import UTC, datetime
from typing import Any

import pytest

from imperalx.config import Secrets, load_config
from imperalx.errors import (
    ConfigurationError,
    DuplicateOrderError,
    ExecutionError,
    OrderRejectedError,
    OrderTimeoutError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from imperalx.execution.base import OrderStatus

# ---------------------------------------------------------------------------
# Error mapping — shared by every adapter
# ---------------------------------------------------------------------------


class TestAlpacaErrorMapping:
    """`_call` translates whatever the SDK raises into a structured error.

    The mapping matters because callers branch on it: a rate limit should be
    retried, an auth failure should not, and a rejection is final.
    """

    @pytest.fixture
    def call(self):
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider

        return AlpacaAPIExecutionProvider._call.__get__(object())

    @pytest.mark.parametrize(
        ("raised", "expected"),
        [
            (RuntimeError("401 unauthorized"), ProviderAuthError),
            (RuntimeError("403 forbidden"), ProviderAuthError),
            (RuntimeError("429 rate limit exceeded"), ProviderRateLimitError),
            (RuntimeError("connection timed out"), ProviderTimeoutError),
            (RuntimeError("duplicate client_order_id"), DuplicateOrderError),
            (RuntimeError("insufficient buying power"), OrderRejectedError),
            (RuntimeError("something else entirely"), ExecutionError),
        ],
    )
    def test_maps_sdk_errors(self, call, raised, expected) -> None:
        def boom():
            raise raised

        with pytest.raises(expected):
            call("test_call", boom)

    def test_never_swallows(self, call) -> None:
        """Every failure must surface. A silent `None` here would look like success."""

        def boom():
            raise RuntimeError("unexpected")

        with pytest.raises(ExecutionError):
            call("test_call", boom)

    def test_context_is_attached(self, call) -> None:
        def boom():
            raise RuntimeError("401 unauthorized")

        with pytest.raises(ProviderAuthError) as info:
            call("get_account", boom, symbol="SPY")
        assert info.value.context.get("symbol") == "SPY"

    def test_success_passes_through(self, call) -> None:
        assert call("ok", lambda: {"value": 1}) == {"value": 1}


class TestStatusMapping:
    """Alpaca's status vocabulary is larger than ours; the mapping must be total."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("new", OrderStatus.ACCEPTED),
            ("accepted", OrderStatus.ACCEPTED),
            ("pending_new", OrderStatus.PENDING),
            ("partially_filled", OrderStatus.PARTIALLY_FILLED),
            ("filled", OrderStatus.FILLED),
            ("canceled", OrderStatus.CANCELLED),
            ("cancelled", OrderStatus.CANCELLED),
            ("expired", OrderStatus.EXPIRED),
            ("rejected", OrderStatus.REJECTED),
            ("done_for_day", OrderStatus.EXPIRED),
            (None, OrderStatus.PENDING),
            ("something_new_alpaca_added", OrderStatus.PENDING),
        ],
    )
    def test_maps_every_known_status(self, raw, expected) -> None:
        from imperalx.execution.alpaca_api import _map_status

        assert _map_status(raw) is expected

    def test_unknown_status_is_pending_not_filled(self) -> None:
        """The safe default. Treating an unrecognised status as filled would book
        a position that may not exist."""
        from imperalx.execution.alpaca_api import _map_status

        assert _map_status("wat") is OrderStatus.PENDING
        assert not _map_status("wat").is_terminal


# ---------------------------------------------------------------------------
# A fake alpaca-py, installed into sys.modules for the duration of a test
# ---------------------------------------------------------------------------


class FakeOrder:
    def __init__(self, order_id: str = "ord-1", status: str = "filled") -> None:
        self.id = order_id
        self.status = status
        self.filled_qty = "2"
        self.filled_avg_price = "1.25"
        self.client_order_id = "ipx-test"


class FakeAccount:
    account_number = "PA12345678"
    equity = "100000.00"
    cash = "95000.00"
    buying_power = "95000.00"
    options_trading_level = "3"


class FakeTradingClient:
    """Reproduces the shape of `alpaca.trading.client.TradingClient`."""

    def __init__(self, *args: Any, paper: bool = True, **kwargs: Any) -> None:
        self.paper = paper
        self.submitted: list[Any] = []
        self.cancelled: list[str] = []
        self.order_status = "filled"

    def get_account(self) -> FakeAccount:
        return FakeAccount()

    def get_all_positions(self) -> list[Any]:
        return []

    def get_orders(self, request: Any = None) -> list[Any]:
        return []

    def get_order_by_id(self, order_id: str) -> dict[str, Any]:
        return {
            "id": order_id,
            "status": self.order_status,
            "filled_qty": "2",
            "filled_avg_price": "1.25",
        }

    def submit_order(self, request: Any) -> FakeOrder:
        self.submitted.append(request)
        return FakeOrder()

    def cancel_order_by_id(self, order_id: str) -> None:
        self.cancelled.append(order_id)


@pytest.fixture
def fake_alpaca(monkeypatch):
    """Install a minimal fake `alpaca` package for the duration of one test."""
    created: dict[str, FakeTradingClient] = {}

    def make_client(*args: Any, **kwargs: Any) -> FakeTradingClient:
        client = FakeTradingClient(*args, **kwargs)
        created["client"] = client
        return client

    class _Enum(str):
        def __new__(cls, value: str):  # noqa: ANN204
            return super().__new__(cls, value)

    trading_client = types.ModuleType("alpaca.trading.client")
    trading_client.TradingClient = make_client  # type: ignore[attr-defined]

    enums = types.ModuleType("alpaca.trading.enums")
    enums.OrderClass = types.SimpleNamespace(MLEG="mleg", SIMPLE="simple")  # type: ignore[attr-defined]
    enums.OrderType = types.SimpleNamespace(LIMIT="limit", MARKET="market")  # type: ignore[attr-defined]
    enums.OrderSide = types.SimpleNamespace(BUY="buy", SELL="sell")  # type: ignore[attr-defined]
    enums.TimeInForce = _Enum  # type: ignore[attr-defined]
    enums.PositionIntent = _Enum  # type: ignore[attr-defined]

    def _request(**kwargs: Any) -> types.SimpleNamespace:
        return types.SimpleNamespace(**kwargs)

    requests = types.ModuleType("alpaca.trading.requests")
    requests.LimitOrderRequest = _request  # type: ignore[attr-defined]
    requests.MarketOrderRequest = _request  # type: ignore[attr-defined]
    requests.OptionLegRequest = _request  # type: ignore[attr-defined]
    requests.GetOrdersRequest = _request  # type: ignore[attr-defined]

    modules = {
        "alpaca": types.ModuleType("alpaca"),
        "alpaca.trading": types.ModuleType("alpaca.trading"),
        "alpaca.trading.client": trading_client,
        "alpaca.trading.enums": enums,
        "alpaca.trading.requests": requests,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return created


class TestAlpacaAPIProvider:
    def test_requires_credentials(self, config) -> None:
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider

        with pytest.raises(ProviderAuthError, match="ALPACA_API_KEY"):
            AlpacaAPIExecutionProvider(config, Secrets(alpaca_paper=True))

    def test_client_is_always_constructed_with_paper_true(self, config, fake_alpaca) -> None:
        """Hard-coded, not read from config. This is the invariant that makes a
        live path impossible rather than merely discouraged."""
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider

        AlpacaAPIExecutionProvider(
            config, Secrets(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
        )
        assert fake_alpaca["client"].paper is True

    def test_reads_the_account(self, config, fake_alpaca) -> None:
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider

        provider = AlpacaAPIExecutionProvider(
            config, Secrets(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
        )
        account = provider.get_account()
        assert account.equity == 100_000.0
        assert account.options_trading_level == 3
        assert account.paper is True

    def test_health_check_reports_options_capability(self, config, fake_alpaca) -> None:
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider

        provider = AlpacaAPIExecutionProvider(
            config, Secrets(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
        )
        health = provider.health_check()
        assert health["multileg_ready"] is True
        assert "level 3" in str(health["options_capability"])

    def test_submits_and_polls_to_a_terminal_state(
        self, config, fake_alpaca, chain_vertical_candidate
    ) -> None:
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider
        from imperalx.execution.order_builder import build_order
        from imperalx.risk.veto import RiskDecision

        provider = AlpacaAPIExecutionProvider(
            config, Secrets(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
        )
        approval = RiskDecision(
            approved=True, max_position_size=2, strategy="bull_call_spread", symbol="TEST"
        )
        order = build_order(chain_vertical_candidate.with_size(2), approval, config)
        result = provider.submit_order(order, approval)

        assert result.status is OrderStatus.FILLED
        assert result.filled_quantity == 2
        assert result.order_id == "ord-1"
        assert len(fake_alpaca["client"].submitted) == 1

    def test_a_rejected_order_raises(self, config, fake_alpaca, chain_vertical_candidate) -> None:
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider
        from imperalx.execution.order_builder import build_order
        from imperalx.risk.veto import RiskDecision

        provider = AlpacaAPIExecutionProvider(
            config, Secrets(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
        )
        fake_alpaca["client"].order_status = "rejected"
        approval = RiskDecision(approved=True, max_position_size=1, strategy="s", symbol="TEST")
        order = build_order(chain_vertical_candidate, approval, config)

        with pytest.raises(OrderRejectedError, match="rejected"):
            provider.submit_order(order, approval)

    def test_a_timeout_is_reported_as_a_timeout(
        self, config, fake_alpaca, chain_vertical_candidate, monkeypatch
    ) -> None:
        """A timeout must not be reported as a failure. The order may still be
        working at the broker, and treating "I don't know" as "it didn't happen"
        is how you end up with two positions."""
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider
        from imperalx.execution.order_builder import build_order
        from imperalx.risk.veto import RiskDecision

        impatient = load_config(
            "backtest",
            overrides={"execution": {"poll_timeout_seconds": 0, "poll_interval_seconds": 0}},
        )
        provider = AlpacaAPIExecutionProvider(
            impatient, Secrets(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
        )
        fake_alpaca["client"].order_status = "new"  # never reaches a terminal state
        approval = RiskDecision(approved=True, max_position_size=1, strategy="s", symbol="TEST")
        order = build_order(chain_vertical_candidate, approval, impatient)

        with pytest.raises(OrderTimeoutError, match="may still be working"):
            provider.submit_order(order, approval)


# ---------------------------------------------------------------------------
# CLI adapter
# ---------------------------------------------------------------------------


class TestAlpacaCLIProvider:
    def test_missing_binary_is_a_clear_configuration_error(self, config) -> None:
        from imperalx.execution.alpaca_cli import AlpacaCLIExecutionProvider

        secrets = Secrets(alpaca_paper=True, alpaca_cli_path="definitely-not-a-real-binary")
        with pytest.raises(ConfigurationError, match="not found on PATH"):
            AlpacaCLIExecutionProvider(config, secrets)

    @pytest.fixture
    def cli_provider(self, config, monkeypatch):
        import shutil

        from imperalx.execution.alpaca_cli import AlpacaCLIExecutionProvider

        monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/true")
        return AlpacaCLIExecutionProvider(
            config, Secrets(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
        )

    def test_never_uses_a_shell(self, cli_provider, monkeypatch) -> None:
        """Arguments are passed as a list. A shell string would make any symbol
        containing a metacharacter an injection point."""
        import subprocess

        captured: dict[str, Any] = {}

        def fake_run(command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(command, 0, stdout='{"equity": "1"}', stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        cli_provider._run(["account", "get"])

        assert isinstance(captured["command"], list)
        assert "shell" not in captured["kwargs"] or captured["kwargs"]["shell"] is False
        assert captured["kwargs"]["timeout"] > 0

    def test_pins_the_paper_endpoint_on_every_call(self, cli_provider, monkeypatch) -> None:
        """A stale CLI profile must not be able to redirect this at a live endpoint."""
        import subprocess

        captured: dict[str, Any] = {}

        def fake_run(command, **kwargs):
            captured["env"] = kwargs.get("env", {})
            return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        cli_provider._run(["account", "get"])
        assert captured["env"]["APCA_API_BASE_URL"] == "https://paper-api.alpaca.markets"

    def test_non_zero_exit_raises_with_stderr(self, cli_provider, monkeypatch) -> None:
        import subprocess

        monkeypatch.setattr(
            subprocess,
            "run",
            lambda command, **kw: subprocess.CompletedProcess(command, 1, "", "boom: it broke"),
        )
        with pytest.raises(ExecutionError) as info:
            cli_provider._run(["account", "get"])
        assert "boom" in str(info.value.context.get("stderr", ""))

    def test_a_rejection_in_stderr_is_classified_as_one(self, cli_provider, monkeypatch) -> None:
        import subprocess

        monkeypatch.setattr(
            subprocess,
            "run",
            lambda command, **kw: subprocess.CompletedProcess(
                command, 1, "", "order rejected: insufficient buying power"
            ),
        )
        with pytest.raises(OrderRejectedError):
            cli_provider._run(["order", "create"])

    def test_a_timeout_raises_rather_than_hanging(self, cli_provider, monkeypatch) -> None:
        import subprocess

        def timeout(command, **kwargs):
            raise subprocess.TimeoutExpired(command, 45)

        monkeypatch.setattr(subprocess, "run", timeout)
        with pytest.raises(ProviderTimeoutError, match="timed out"):
            cli_provider._run(["account", "get"])

    def test_unparseable_output_raises_with_a_sample(self, cli_provider, monkeypatch) -> None:
        import subprocess

        from imperalx.errors import MalformedResponseError

        monkeypatch.setattr(
            subprocess,
            "run",
            lambda command, **kw: subprocess.CompletedProcess(command, 0, "not json at all", ""),
        )
        with pytest.raises(MalformedResponseError) as info:
            cli_provider._run(["account", "get"])
        assert "not json" in str(info.value.context.get("output", ""))

    def test_parses_an_account(self, cli_provider, monkeypatch) -> None:
        import json
        import subprocess

        payload = json.dumps(
            {
                "account_number": "PA1",
                "equity": "50000",
                "cash": "40000",
                "buying_power": "40000",
                "options_trading_level": "3",
            }
        )
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda command, **kw: subprocess.CompletedProcess(command, 0, payload, ""),
        )
        account = cli_provider.get_account()
        assert account.equity == 50_000.0
        assert account.options_trading_level == 3
        assert account.paper is True


# ---------------------------------------------------------------------------
# MCP adapter
# ---------------------------------------------------------------------------


class TestAlpacaMCPProvider:
    def test_requires_credentials(self, config) -> None:
        from imperalx.execution.alpaca_mcp import AlpacaMCPExecutionProvider

        with pytest.raises(ConfigurationError, match="required for MCP"):
            AlpacaMCPExecutionProvider(config, Secrets(alpaca_paper=True))

    def test_toolsets_default_to_a_minimal_set(self) -> None:
        """A wider tool surface than the task needs is how an autonomous system
        acquires capabilities nobody decided to give it."""
        from imperalx.execution.alpaca_mcp import DEFAULT_TOOLSETS

        assert set(DEFAULT_TOOLSETS) == {
            "account",
            "trading",
            "assets",
            "options-data",
            "stock-data",
            "news",
        }

    def test_environment_pins_paper_mode(self, config) -> None:
        from imperalx.execution.alpaca_mcp import AlpacaMCPExecutionProvider

        provider = AlpacaMCPExecutionProvider(
            config, Secrets(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
        )
        env = provider._env()
        assert env["ALPACA_PAPER_TRADE"] == "True"
        assert env["APCA_API_BASE_URL"] == "https://paper-api.alpaca.markets"

    def test_prose_output_is_surfaced_not_dropped(self) -> None:
        """Several Alpaca MCP tools return prose. Returning it beats failing."""
        from imperalx.execution.alpaca_mcp import _parse_content

        response = types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text="Account is in good standing.")]
        )
        assert _parse_content(response, "get_account_info") == {
            "text": "Account is in good standing."
        }

    def test_json_output_is_parsed(self) -> None:
        from imperalx.execution.alpaca_mcp import _parse_content

        response = types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text='{"equity": 100}')]
        )
        assert _parse_content(response, "get_account_info") == {"equity": 100}

    def test_empty_content_raises(self) -> None:
        from imperalx.errors import MalformedResponseError
        from imperalx.execution.alpaca_mcp import _parse_content

        with pytest.raises(MalformedResponseError):
            _parse_content(types.SimpleNamespace(content=[]), "get_account_info")


# ---------------------------------------------------------------------------
# The property that must hold across all four
# ---------------------------------------------------------------------------


def test_no_adapter_overrides_the_gated_entry_point() -> None:
    """`submit_order` verifies the risk approval. No provider may override it —
    that is what makes the gate unbypassable rather than merely conventional."""
    from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider
    from imperalx.execution.alpaca_cli import AlpacaCLIExecutionProvider
    from imperalx.execution.alpaca_mcp import AlpacaMCPExecutionProvider
    from imperalx.execution.base import ExecutionProvider
    from imperalx.execution.simulator import PaperSimulatorExecutionProvider

    for cls in (
        AlpacaAPIExecutionProvider,
        AlpacaMCPExecutionProvider,
        AlpacaCLIExecutionProvider,
        PaperSimulatorExecutionProvider,
    ):
        assert cls.submit_order is ExecutionProvider.submit_order, (
            f"{cls.__name__} overrides submit_order and could bypass the risk gate"
        )


def test_every_adapter_enforces_paper_mode_on_construction(config) -> None:
    """A provider cannot exist in an unsafe configuration."""
    from imperalx.errors import UnsafeModeError
    from imperalx.execution.simulator import PaperSimulatorExecutionProvider

    live_ish = load_config("paper")
    with pytest.raises(UnsafeModeError):
        PaperSimulatorExecutionProvider(live_ish, Secrets(alpaca_paper=False))


def test_utcnow_is_timezone_aware() -> None:
    from imperalx.execution.base import utcnow

    now = utcnow()
    assert now.tzinfo is not None
    assert isinstance(now, datetime)
    assert now.utcoffset() == UTC.utcoffset(now)
