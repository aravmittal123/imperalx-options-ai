"""Dashboard views.

Each module exposes a single ``render(ctx: DashboardContext) -> None``. Pages
render; they do not compute and they cannot trade. Anything that looks like a
calculation belongs in ``src/imperalx/`` where it is unit-tested, not here where
it would exist only in a browser.

``app.py`` declares the navigation explicitly via ``st.navigation``, which is
also what stops Streamlit from treating this directory as an auto-discovered
multipage app.
"""

from __future__ import annotations

__all__ = [
    "audit",
    "candidates",
    "decision",
    "market",
    "overview",
    "performance",
    "positions",
    "risk",
]
