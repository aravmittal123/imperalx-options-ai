"""Trade Audit: the append-only record of what happened and in what order.

An audit trail whose entries can be filtered but not edited is what makes a
decision reproducible after the fact. Everything on this page is read from the
audit log and the journal exactly as written.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any

import streamlit as st

from components.theme import truncate
from components.widgets import caveat
from context import DashboardContext

MAX_ENTRIES = 300


def render(ctx: DashboardContext) -> None:
    st.header("Trade Audit")
    st.caption(
        "Every stage of every run this session, in order. This is the record a "
        "decision is reconstructed from — not a summary of one."
    )

    tab_audit, tab_journal, tab_decisions = st.tabs(
        ["Decision log", "Trade journal", "Recorded decisions"]
    )

    with tab_audit:
        _audit(ctx)
    with tab_journal:
        _journal(ctx)
    with tab_decisions:
        _decisions(ctx)


def _audit(ctx: DashboardContext) -> None:
    entries: list[dict[str, Any]] = list(getattr(ctx.pipeline.audit, "entries", []) or [])
    if not entries:
        st.info(
            "No audit entries yet in this dashboard process. Entries accumulate "
            "as runs happen; the durable copy is written to "
            f"`{ctx.config.logging.audit_log}`."
        )
        return

    stages = sorted({str(e.get("stage", "")) for e in entries})
    chosen = st.multiselect("Stages", stages, default=stages, key="audit_stages")
    query = st.text_input("Filter (substring match on the entry)", key="audit_query")

    shown = [e for e in entries if str(e.get("stage", "")) in chosen]
    if query:
        needle = query.lower()
        shown = [e for e in shown if needle in json.dumps(e, default=str).lower()]

    st.caption(f"{len(shown)} of {len(entries)} entries")
    for entry in reversed(shown[-MAX_ENTRIES:]):
        label = f"#{entry.get('seq', '?')} — {entry.get('stage', 'unknown')}"
        detail = entry.get("symbol") or entry.get("session_id") or ""
        with st.expander(truncate(f"{label}  {detail}", 90)):
            st.json(entry)

    if len(shown) > MAX_ENTRIES:
        caveat(f"Showing the most recent {MAX_ENTRIES} of {len(shown)} matching entries.")


def _journal(ctx: DashboardContext) -> None:
    trades = ctx.trades()
    if not trades:
        st.caption(
            "No trades recorded yet. Run `imperalx backtest` or "
            "`imperalx paper session` to populate the journal."
        )
        return

    import pandas as pd

    frame = pd.DataFrame(trades)
    drop = [c for c in ("payload", "id") if c in frame.columns]
    st.dataframe(frame.drop(columns=drop), width="stretch", hide_index=True)
    st.caption(f"{len(trades)} rows from `{ctx.config.runtime.feature_store}`")

    with st.expander("One trade in full"):
        ids = [str(t.get("trade_id")) for t in trades]
        chosen = st.selectbox("Trade", ids, key="journal_trade")
        record = next(t for t in trades if str(t.get("trade_id")) == chosen)
        payload = record.get("payload")
        if isinstance(payload, str):
            with contextlib.suppress(json.JSONDecodeError):
                record = {**record, "payload": json.loads(payload)}
        st.json(record)


def _decisions(ctx: DashboardContext) -> None:
    rows = ctx.store.all_decisions()
    if not rows:
        st.caption("No decisions recorded yet.")
        return

    import pandas as pd

    frame = pd.DataFrame(rows)
    st.dataframe(frame, width="stretch", hide_index=True)
    counts = frame["decision"].value_counts().to_dict()
    st.caption("  ·  ".join(f"{k}: {v}" for k, v in counts.items()))
    caveat(
        "NO_TRADE rows are recorded with the same weight as trades. A system that "
        "only logged the days it acted would look far more decisive than it is."
    )
