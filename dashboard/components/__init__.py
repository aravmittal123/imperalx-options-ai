"""Reusable dashboard components.

Kept separate from the pages so that a change to how a metric is *rendered*
cannot become a change to what it *means*. Every component in here is pure
presentation: it takes already-computed values and draws them. None of them
compute a number, and none of them can trigger a trade.
"""
