# Paper trading

```bash
imperalx paper session --cycles 5 --interval 300     # dry run by default
imperalx paper session --cycles 5 --execute          # actually submit paper orders
imperalx paper positions
imperalx paper status
imperalx paper reconcile
```

`--execute` is required to submit anything. Without it the session runs the full
loop, prints exactly what it would have done, and persists nothing — which is
the mode to demo in, because a demo that leaves state behind is a demo you
cannot run twice.

> Everything here is paper. `enforce_paper_mode` runs in the session
> constructor, so a session cannot be built outside paper or backtest mode at
> all. See [Paper-mode enforcement](../README.md#paper-mode-enforcement).

## The cycle

One cycle, in this order:

```
reconcile → mark → manage (exits) → halt check → decide → enter → persist
```

The order is the design. Three parts of it are worth stating explicitly:

**Exits before entries.** A cycle that entered first would size new positions
against a portfolio still holding trades it is about to close, and would
occasionally refuse a good entry because of exposure that no longer exists by
the end of the same cycle.

**Reconciliation halts; it never corrects.** If the broker's positions and the
session's own record disagree, the session stops trading and says so. Silently
adopting the broker's view would hide the bug that caused the divergence, and
silently adopting the local view would trade against a position that is really
there.

**A position that cannot be priced is never acted on.** If any leg of a
structure has no quote, the position is left alone rather than marked from a
partial set. `lifecycle.leg_quotes` returns `None` rather than a partial result,
because three legs out of four produces a number that looks complete.

The one exception is expiry: an expired position settles at intrinsic value,
which needs only the underlying price, so it settles even when its option quotes
are unavailable.

## Exits

Exit rules live in `imperalx/execution/lifecycle.py` and are shared with the
backtester. There is one implementation, and a test asserts the backtester has
not grown its own — otherwise a strategy could exit on a profit target in
research and drift to expiry in production, and the backtest would be measuring
something the system does not do.

| `exit_rule` | Behaviour |
|---|---|
| `fixed_days` | Close after `hold_days`. Predictable, easy to attribute — the research default. |
| `expiry` | Hold to expiration. Realistic for defined-risk structures; ties up the risk budget. |
| `target_or_stop` | Profit target or stop, both as fractions of `max_loss`, with a time stop underneath at `hold_days × 3`. |

The time stop under `target_or_stop` is not decoration. Without it a position
that reaches neither threshold drifts to expiry, which is not what "target or
stop" means and quietly changes the strategy's holding-period profile.

Exits do **not** consult the risk engine. Closing a position reduces risk, and a
gate that could block an exit would be a gate that traps you in a losing trade.
They still pass through `submit_order`, which requires a `RiskDecision` — so the
session constructs one sized exactly to the position being closed. It cannot
authorise anything else: the size is the position's own, and the order builder
emits closing intents only.

## Restarts

State is persisted to the feature store: open positions with their exact legs,
the peak equity the drawdown is measured from, the session id, and the equity
curve.

On startup the session rebuilds the portfolio from that state plus the broker's
reported equity, then sets cash to `equity − market_value` — the broker's equity
already reflects the open positions, so re-debiting their cost would double-count
them.

A session that forgot its positions would size the next trade against a
portfolio it believes is empty. That is the most dangerous possible restart bug,
because nothing looks wrong. `tests/execution/test_session.py` runs cycles,
constructs a fresh session against the same store, and asserts the restored
positions have identical ids and identical legs.

## Halts

The session stops opening new positions when:

- reconciliation fails;
- drawdown exceeds `risk.max_drawdown`.

A halt stops **entries**. Exits continue, because the response to a drawdown is
not to freeze while positions keep moving.

## What is not modelled

The simulator crosses a fixed fraction of the spread and assumes quotes do not
move between decision and fill. It does not model market impact, partial fills,
queue position, halts, an exchange rejecting a spread order, or early assignment
on short legs. Real fills are worse than these.

Against Alpaca's paper endpoint, fills come from Alpaca rather than the
simulator — but paper fills are still not live fills, and a paper account never
teaches you what your order does to the book.

## Related

- [`risk_management.md`](risk_management.md) — the limits and the veto
- [`backtesting.md`](backtesting.md) — the same loop over history
- [`dashboard.md`](dashboard.md) — reading session state
- [`alpaca_setup.md`](alpaca_setup.md) — credentials and connectivity
