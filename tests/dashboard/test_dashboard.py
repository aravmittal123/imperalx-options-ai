"""The dashboard is executed, not just imported.

Streamlit code fails at render time, not import time: a wrong attribute name on
a page is invisible until someone clicks that tab. `AppTest` runs the real
script in-process and raises whatever the page would have raised in a browser,
so every view here is genuinely rendered.

The second thing these tests protect is the property the dashboard claims about
itself: that it cannot trade. That is asserted structurally — there is no
execution provider anywhere in its object graph — rather than by checking that
no button says "submit".
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="dashboard extra not installed")

from streamlit.testing.v1 import AppTest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
APP = REPO_ROOT / "dashboard" / "app.py"
DASHBOARD = REPO_ROOT / "dashboard"

PAGES = [
    "Overview",
    "Current Market",
    "Strategy Candidates",
    "AI Decision",
    "Risk Gate",
    "Positions & P&L",
    "Performance",
    "Trade Audit",
]


@pytest.fixture(autouse=True)
def _isolated_paths(tmp_path, monkeypatch):
    """Never let a test write into the repository's own data directory."""
    monkeypatch.setenv("FEATURE_STORE", str(tmp_path / "feature_store.sqlite"))
    monkeypatch.setenv("AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "artifacts"))
    # Cached resources are keyed by environment name, not by these paths.
    import streamlit as st

    st.cache_resource.clear()
    for module in [m for m in sys.modules if m == "context" or m.startswith("pages.")]:
        sys.modules.pop(module, None)
    yield
    st.cache_resource.clear()


# ---------------------------------------------------------------------------
# Every page renders
# ---------------------------------------------------------------------------


def test_the_app_starts() -> None:
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception, str(app.exception)
    assert [h.value for h in app.header], "the entrypoint rendered no header"


def test_the_navigation_declares_every_view() -> None:
    import app as entrypoint

    assert [title for title, _path, _module in entrypoint.VIEWS] == PAGES
    paths = [path for _title, path, _module in entrypoint.VIEWS]
    assert len(set(paths)) == len(paths), "two views share a URL path"


def test_every_page_renders_against_a_live_context() -> None:
    """Renders all eight views for real. An AttributeError here is a real bug."""
    script = REPO_ROOT / "tests" / "dashboard" / "_render_all.py"
    app = AppTest.from_file(str(script), default_timeout=300)
    app.run()
    assert not app.exception, str(app.exception)

    rendered = " | ".join(h.value for h in app.header)
    for page in PAGES:
        assert page in rendered, f"{page} did not render its header; got: {rendered}"

    # Guard against the pages "passing" by all rendering their error branch:
    # the harness must have reached a real decision.
    banner = [m.value for m in app.markdown if str(m.value).startswith("outcome: ")]
    assert banner, "the harness did not report an outcome"
    outcome = banner[0].removeprefix("outcome: ")
    assert outcome in {"approved", "vetoed", "no_trade"}, (
        f"the pipeline did not complete: outcome={outcome}"
    )

    subheaders = " | ".join(h.value for h in app.subheader)
    assert "Veto authority" in subheaders
    assert "Limits in force" in subheaders


def test_session_driven_pages_render_with_real_state() -> None:
    """Positions and Performance, rendered against a store a session has filled.

    Their empty state is the state least likely to break, so it is not the one
    worth testing on its own.
    """
    script = REPO_ROOT / "tests" / "dashboard" / "_render_session.py"
    app = AppTest.from_file(str(script), default_timeout=600)
    app.run()
    assert not app.exception, str(app.exception)

    stats = {
        line.split(": ")[0]: int(line.split(": ")[1])
        for line in (str(m.value) for m in app.markdown)
        if ": " in line and line.split(": ")[1].isdigit()
    }
    assert stats.get("equity_points", 0) >= 2, f"no equity curve was recorded: {stats}"
    assert stats["restored_equity_points"] == stats["equity_points"], (
        "the persisted equity curve does not match the session's own"
    )
    assert stats["restored_positions"] == stats["open_positions"], (
        "the dashboard sees a different set of open positions than the session holds"
    )

    rendered = " | ".join(h.value for h in app.header)
    for page in ("Overview", "Positions & P&L", "Performance", "Trade Audit"):
        assert page in rendered

    subheaders = " | ".join(h.value for h in app.subheader)
    assert "Equity curve" in subheaders
    assert "Paper session" in subheaders


@pytest.mark.parametrize("outcome", ["approved", "vetoed", "no_trade", "error", "incomplete"])
def test_every_outcome_has_a_rendering(outcome: str) -> None:
    """No outcome falls through to an unlabelled state."""
    from components.theme import OUTCOME, outcome_badge

    assert outcome in OUTCOME
    badge = outcome_badge(outcome)
    assert outcome.replace("_", " ").upper() in badge
    assert badge[0] != " "


# ---------------------------------------------------------------------------
# It cannot trade
# ---------------------------------------------------------------------------


def test_the_dashboard_holds_no_execution_provider() -> None:
    """Structural, not cosmetic: nothing in the context can reach a broker."""
    import context as dashboard_context

    fields = set(dashboard_context.DashboardContext.__dataclass_fields__)
    assert "broker" not in fields
    assert "execution" not in fields
    assert "execution_provider" not in fields

    source = (DASHBOARD / "context.py").read_text()
    assert "build_execution_provider" not in source
    assert "submit_order" not in source


def test_no_dashboard_module_imports_an_execution_provider() -> None:
    banned = ("submit_order", "build_execution_provider", "ExecutionProvider")
    offenders: list[str] = []
    for path in sorted(DASHBOARD.rglob("*.py")):
        text = path.read_text()
        for term in banned:
            # `risk.py` names the gate in prose; code would need an import.
            if f"import {term}" in text or f"{term}(" in text:
                offenders.append(f"{path.name}: {term}")
    assert not offenders, f"the dashboard must not be able to trade: {offenders}"


def test_no_live_mode_control_exists() -> None:
    """Spec: no casual UI control may switch the system to live trading."""
    for path in sorted(DASHBOARD.rglob("*.py")):
        text = path.read_text()
        assert "IMPERALX_I_UNDERSTAND_THIS_IS_NOT_PAPER" not in text
        assert 'mode = "live"' not in text
        assert "EXECUTION_MODE" not in text


# ---------------------------------------------------------------------------
# Presentation invariants
# ---------------------------------------------------------------------------


def test_missing_measurements_never_render_as_zero() -> None:
    from components.theme import money, num, pct, signed_money

    assert pct(None) == "—"
    assert money(None) == "—"
    assert num(None) == "—"
    assert signed_money(None) == "—"
    assert pct(0.0) == "0.00%"  # a real zero still reads as zero


def test_every_page_module_exposes_render() -> None:
    import pages

    for name in pages.__all__:
        module = __import__(f"pages.{name}", fromlist=[name])
        assert callable(module.render), f"pages/{name}.py has no render()"
