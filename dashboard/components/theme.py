"""Shared vocabulary: colours, labels and formatters.

Centralised so that "vetoed" is red in every view and a `None` renders as an
em-dash rather than as `0.00%` anywhere. That second one matters more than it
sounds: a missing measurement drawn as zero is a missing measurement that looks
like a fact.
"""

from __future__ import annotations

from typing import Any

#: One colour per decision outcome, used everywhere.
OUTCOME = {
    "approved": ("🟢", "green", "The risk engine approved this trade"),
    "executed": ("🟢", "green", "Submitted to the paper account"),
    "vetoed": ("🔴", "red", "The risk engine refused this trade"),
    "no_trade": ("🟡", "yellow", "Nothing met the bar — the system declined"),
    "error": ("🟣", "magenta", "The run could not complete"),
    "incomplete": ("⚪", "white", "The run stopped before a decision"),
}

REGIME_COLOUR = {
    "bullish": "green",
    "bearish": "red",
    "neutral": "grey",
    "low": "blue",
    "normal": "grey",
    "high": "orange",
    "trending": "green",
    "range_bound": "blue",
    "transitional": "grey",
    "event_active": "orange",
}


def outcome_badge(outcome: str) -> str:
    icon, _colour, _note = OUTCOME.get(outcome, ("⚪", "white", ""))
    return f"{icon} {outcome.replace('_', ' ').upper()}"


def outcome_note(outcome: str) -> str:
    return OUTCOME.get(outcome, ("", "", ""))[2]


def pct(value: float | None, digits: int = 2) -> str:
    """A missing measurement must never render as zero."""
    return "—" if value is None else f"{value:.{digits}%}"


def money(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"${value:,.{digits}f}"


def num(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def signed_money(value: float | None) -> str:
    if value is None:
        return "—"
    colour = "green" if value >= 0 else "red"
    return f":{colour}[${value:,.2f}]"


def regime_chips(label: str) -> str:
    """Render a `trend|vol|condition|event` label as coloured chips."""
    if not label:
        return "—"
    parts = label.split("|")
    return "  ".join(f":{REGIME_COLOUR.get(p, 'grey')}[{p}]" for p in parts)


def truncate(text: Any, limit: int = 70) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"
