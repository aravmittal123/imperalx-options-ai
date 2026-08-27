"""Report-generation tests.

The report is what gets quoted, so these tests are mostly about honesty: that the
synthetic-data warning appears first, that thin samples carry their caveats, and
that a run producing no trades renders a real report rather than crashing.
"""

from __future__ import annotations

from datetime import date

import pytest

from imperalx.backtesting.engine import BacktestResult
from imperalx.backtesting.reports import (
    SYNTHETIC_WARNING,
    render_markdown,
    write_all,
    write_strategy_comparison,
    write_trades,
)
from imperalx.portfolio.portfolio import Portfolio


@pytest.fixture
def empty_result() -> BacktestResult:
    return BacktestResult(
        config_env="backtest",
        symbols=["SPY"],
        start=date(2024, 1, 2),
        end=date(2025, 6, 30),
        initial_equity=100_000.0,
        portfolio=Portfolio(initial_equity=100_000.0),
        decisions=[{"outcome": "no_trade"}] * 40,
        days_simulated=300,
        in_sample_end=date(2025, 1, 16),
    )


class TestMarkdown:
    def test_synthetic_warning_comes_first(self, empty_result) -> None:
        """A reader who stops after the headline must already have read the caveat."""
        text = render_markdown(empty_result, synthetic=True)
        warning_position = text.index("synthetic market generator")
        performance_position = text.index("## Performance")
        assert warning_position < performance_position

    def test_warning_is_omitted_for_real_data(self, empty_result) -> None:
        text = render_markdown(empty_result, synthetic=False)
        assert "synthetic market generator" not in text

    def test_no_trades_renders_a_real_report(self, empty_result) -> None:
        """Zero trades is a valid outcome, not a crash."""
        text = render_markdown(empty_result)
        assert "# ImperalX backtest report" in text
        assert "declined every opportunity" in text
        assert "`no_trade` | 40" in text

    def test_decision_counts_are_reported(self, empty_result) -> None:
        assert "What the system decided" in render_markdown(empty_result)
        assert "working as designed" in render_markdown(empty_result)

    def test_ratios_are_labelled_as_not_being_sharpe(self, empty_result) -> None:
        text = render_markdown(empty_result)
        assert "Sharpe-like*" in text
        assert "are **not** those ratios" in text

    def test_limitations_section_is_always_present(self, empty_result) -> None:
        text = render_markdown(empty_result)
        assert "## Limitations of this run" in text
        assert "Early assignment" in text
        assert "Real fills are worse" in text

    def test_in_and_out_of_sample_are_separate(self, empty_result) -> None:
        text = render_markdown(empty_result)
        assert "In-sample | Out-of-sample" in text
        assert "matters more than either number" in text


class TestArtifacts:
    def test_write_all_produces_every_file(self, empty_result, tmp_path) -> None:
        written = write_all(empty_result, tmp_path, synthetic=True)
        assert "report" in written and written["report"].exists()
        assert "strategy_comparison" in written and written["strategy_comparison"].exists()
        assert "trades" in written and written["trades"].exists()

    def test_csvs_are_valid_with_no_trades(self, empty_result, tmp_path) -> None:
        comparison = write_strategy_comparison(empty_result, tmp_path / "c.csv")
        trades = write_trades(empty_result, tmp_path / "t.csv")
        assert comparison.read_text(encoding="utf-8").startswith("strategy")
        assert trades.read_text(encoding="utf-8").strip() == "position_id"

    def test_report_is_valid_utf8_markdown(self, empty_result, tmp_path) -> None:
        written = write_all(empty_result, tmp_path)
        text = written["report"].read_text(encoding="utf-8")
        assert text.startswith("# ")
        assert text.count("|---") >= 3  # tables rendered


def test_synthetic_warning_names_the_doc() -> None:
    """The warning must point somewhere a reader can go for the full story."""
    assert "docs/backtesting.md" in SYNTHETIC_WARNING
    assert "not whether any strategy has edge" in SYNTHETIC_WARNING
