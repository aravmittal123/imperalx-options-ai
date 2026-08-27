# Backtesting

## Read this first

**The data bundled with this repository is synthetic.**

Historical option chains are a licensed data product. This repository does not
ship one, so the default provider generates a deterministic simulated market:
GBM with stochastic volatility, a quarterly earnings calendar with IV run-up and
crush, an IV surface with term structure and skew, and microstructure (spreads,
open interest, volume) that decays away from the money.

Running a backtest against it demonstrates that the machinery works end to end —
regimes classify, candidates generate, the risk gate fires, positions mark and
close, P&L accumulates, reports render. **It is not evidence about strategy
performance in real markets**, because the option prices come from a model that
shares assumptions with the system being tested. Every generated report says so
on its first line.

What would make it evidence is described in
[Using real data](#using-real-data).

---

## Running one

```bash
imperalx backtest --env backtest --symbols SPY,QQQ,AAPL,MSFT,NVDA --every 3
```

Or:

```bash
python scripts/run_backtest.py --start 2024-01-02 --end 2025-06-30 --every 3
```

Writes to `artifacts/backtest/`:

| File | Contents |
|---|---|
| `backtest_report.md` | the human-readable report, caveats first |
| `strategy_comparison.csv` | per-strategy metrics |
| `trades.csv` | every trade, for independent analysis |
| `strategy_comparison.png` | equity curve + per-strategy P&L |

---

## How it works

Walk-forward, one trading day at a time. On each day:

1. mark open positions (re-pricing legs that have drifted outside the current
   chain via `provider.price_contracts`);
2. apply exit rules — profit target, stop, time exit, expiry;
3. run the **same** `ResearchPipeline` the live loop uses;
4. enter whatever the risk engine approved, paying the full cost model.

Step 3 is the important one. There is no separate "backtest strategy logic". A
strategy cannot behave one way in research and another in production, because
there is only one implementation.

---

## The look-ahead guard

This is the protection every result depends on, and it is structural rather than
a convention: the pipeline receives an explicit `asof`, and every provider method
filters to it. A strategy cannot see tomorrow's bar because the bar is not in the
object it is given.

Verified in `tests/backtesting/test_backtest.py::TestLookAheadGuard`, including
that `get_bars_through` **raises** rather than silently returning a short series
when history is insufficient. A short series returned quietly would corrupt every
statistic built on it.

---

## In-sample vs out-of-sample

The window is split at `backtest.out_of_sample_split` (default: the last 30% is
held out). Both halves are traded and **reported separately, never blended**.

The gap between the two columns is the most informative number a backtest
produces:

| Observation | What it means |
|---|---|
| out-of-sample win rate ≥ 15 points below in-sample | the signature of overfitting; the report says so explicitly |
| out-of-sample far *above* in-sample | with these sample sizes, more likely noise or a regime difference between the periods than a real effect |
| broadly consistent | what you want, and still not proof |

A single split is the weakest form of out-of-sample testing. `walk_forward_windows`
in `backtesting/engine.py` generates rolling train/test windows; a strategy that
survives ten consecutive out-of-sample windows has cleared a far higher bar.

---

## The cost model

The single most common way an options backtest lies is by filling at the mid.
Options spreads are wide — often 2–8% of the option's price, wider on four-leg
structures — and the strategy is charged that spread **twice**, on entry and on
exit.

`backtesting/costs.py` wraps the same fill model the simulator and the live
limit-price logic use, so a discrepancy between research and production is not
possible by construction.

Model: cross a configurable fraction of the spread (default half), plus an extra
tick when liquidity is poor, plus per-contract commission and regulatory fees.

**What it still flatters, stated plainly:**

- you always fill at the estimated price;
- quotes do not move between decision and execution;
- size has no market impact;
- a four-leg structure fills as one package;
- expiring positions settle at intrinsic with no assignment fee and no resulting
  share position — realistic for cash-settled index options, optimistic for
  equity options;
- early assignment is not modelled at all.

**Treat backtested costs as a lower bound on real costs.**

---

## The metrics, and what they are worth

`backtesting/metrics.py` computes a dozen, and the report shows them together,
because no single metric is sufficient.

**Why the risk-adjusted ratios are called "Sharpe-*like*".** Sharpe and Sortino
assume returns are roughly normal, i.i.d., and measured over enough periods to
estimate a standard deviation. An options strategy's returns are none of those:
they are skewed by construction (a long straddle loses small often and wins big
rarely; a condor does the reverse), and a 45-trade backtest cannot support the
estimate. The numbers are computed because they are comparable *between
strategies in the same run*, and for no other purpose. Do not quote them as an
equity manager's Sharpe.

**Why `profit_factor` returns `None` with no losses** rather than infinity:
reporting infinity for a strategy that has not yet lost invites treating a small
lucky sample as a perfect strategy.

**Why `annualized_return` refuses windows under 60 days:** annualising a
two-week result is arithmetically valid and completely meaningless.

**Why tail loss is conditional, not a percentile:** it answers "when it goes
badly, how badly" rather than "what is the cutoff". For a short-premium strategy
that wins small many times and loses large once, that distinction is the whole
story.

Metrics carry **caveats** automatically — under 30 trades, under a year, too few
equity observations for a ratio — and the report prints them above the numbers,
not in a footnote.

---

## Regime-conditional performance

The question the whole architecture exists to answer: *which strategy performed
best under which regime?*

The report slices results by each regime dimension independently — trend,
volatility, market condition, event — because the full four-way label fragments
the sample too far to read. `BacktestResult.by_regime()` gives the full label
breakdown when you have the sample size for it.

The research layer refuses to report a finding below 15 trades
(`feedback/statistics.py::MIN_SAMPLE_FOR_CLAIM`) rather than reporting one
quietly. That threshold is itself generous.

---

## Interpreting a result

A representative run on synthetic data, 5 symbols, 18 months, decisions every
3rd trading day:

```
decisions:   {'no_trade': 393, 'vetoed': 107, 'approved': 45}
trades:      45
win rate:    46.7%
profit factor: 1.41
max drawdown:  2.2%
fees:        $196     slippage: $1,141
```

Things worth reading in that:

- **86% of decisions were refusals.** That is the system selecting.
- **Slippage is 6× fees.** Crossing spreads, not commission, is what options
  strategies pay. Any cost model that omits it is wrong by roughly this factor.
- **45 trades is a thin sample.** The win rate's confidence interval spans
  roughly 32–62%. The report says so.
- **It is synthetic.** None of the above is evidence about real markets.

---

## Using real data

Two paths, in increasing order of usefulness:

**Bar fixtures only** — drop `data/fixtures/<SYMBOL>_bars.csv` with columns
`timestamp,open,high,low,close,volume`. The provider will use them for the
underlying. It will then **refuse** to serve option chains for that symbol rather
than mixing real bars with simulated options, because a backtest built on that
mixture would be neither one thing nor the other.

**Recorded option chains** — implement a `DataProvider` over your vendor's
historical chain data and set `data.provider` to it. This is the change that
turns a demonstration into evidence. What you need:

- end-of-day (or intraday) bid/ask per contract, not just last;
- open interest and volume;
- a corporate-actions-adjusted underlying series;
- a real earnings calendar with *confirmed* dates as they were known at the time
  — an as-of-today calendar leaks the future.

Even then, the fill assumptions above still apply.

---

## What a backtest here cannot tell you

- Whether a strategy has edge in real markets (synthetic data).
- Whether you would have got these fills (optimistic fill model).
- What happens on assignment (not modelled).
- What happens in a liquidity crisis (not modelled).
- Whether the result survives regime changes the window did not contain.
- Whether the strategy will keep working — no backtest answers that, ever.

## What it can tell you

- That the pipeline runs end to end without errors.
- That the risk gate fires on the cases it should.
- That a strategy's payoff, sizing and exit logic behave as specified.
- Which strategy the *scoring system* prefers under which regime.
- Roughly how much friction a strategy has to overcome before its thesis matters.
- Whether a change you made altered behaviour, and where.

That last one is why this engine exists at all: it is a regression harness for a
decision system, and it is excellent at that.
