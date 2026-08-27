# Dashboard

```bash
imperalx dashboard                 # or: streamlit run dashboard/app.py
imperalx dashboard --env backtest --port 8501
```

Requires the optional extra:

```bash
pip install -e '.[dashboard]'
```

## What it is, and what it deliberately is not

The dashboard is a **read-only window onto the same pipeline everything else
runs**. It is not a trading terminal, and the distinction is structural rather
than stylistic:

- it holds no execution provider, no order builder, and no broker credentials;
- there is no control on any page that submits, cancels, or modifies an order;
- there is no control that switches the system out of paper mode — the string
  that would be required to attempt it does not appear anywhere under
  `dashboard/`, and `tests/dashboard/test_dashboard.py` asserts that.

A veto shown on the Risk Gate page is a veto that already happened, in the same
deterministic engine the backtester and the paper session use. Nothing on the
page produced it and nothing on the page can undo it.

## Layout

```
dashboard/
  app.py             entrypoint: sys.path, sidebar inputs, navigation
  context.py         builds config/provider/store/pipeline and runs the pipeline once
  components/
    theme.py         colours, outcome vocabulary, formatters
    widgets.py       shared rendering blocks
  pages/
    overview.py      the decision, at a glance
    market.py        regime, volatility, events, chain liquidity
    candidates.py    every structure proposed, and the score behind each
    decision.py      where the LLM is allowed to act, and where it is not
    risk.py          this run's verdict and every limit in force
    positions.py     open positions, equity curve, closed trades
    performance.py   strategy × regime results from the trade journal
    audit.py         the append-only decision log and the journal
```

`pages/` modules are plain modules exposing `render(ctx)`. `app.py` declares the
navigation explicitly through `st.navigation`, which is also what stops
Streamlit from treating the directory as an auto-discovered multipage app and
rendering a second menu built from filenames.

## The views

| View | Reads from | Answers |
|---|---|---|
| Overview | the pipeline run | What did the system decide, and why? |
| Current Market | `MarketState` | What regime is this, and what is volatility doing? |
| Strategy Candidates | candidates + score breakdowns | What was proposed, and how did each score? |
| AI Decision | pipeline + LLM config | Where is the model allowed to act? |
| Risk Gate | `RiskDecision` + `RiskEngine.describe_limits()` | Which checks passed, and what limits are in force? |
| Positions & P&L | persisted session state | What is held right now, and how has equity moved? |
| Performance | the trade journal | Which strategy performed under which regime? |
| Trade Audit | the audit log and journal | What exactly happened, in what order? |

The first five are driven by a live pipeline run for the symbol and date in the
sidebar. The last three read persisted state, so they show whatever the paper
session and the backtester have accumulated in the feature store — nothing at
all if neither has run, which the pages say plainly rather than drawing an empty
account that looks flat.

## Two rules the pages follow

**A missing measurement never renders as zero.** Every formatter in
`components/theme.py` returns an em-dash for `None`. A blank cell in the
strategy × regime matrix means the combination never occurred; it does not mean
the combination broke even. Portfolio Greeks show as `—` when *any* position
lacks them, because the net of a partial set is a smaller number that looks
complete.

**Sample size travels with the number.** Any slice under twenty trades is
labelled thin, and the pages say so in words. A 67% win rate over six trades is
a description of what happened, not an estimate of what will happen.

## Synthetic data

When the configured provider is `fixture` or `synthetic`, every page carries a
banner saying so. Those prices come from a model that shares assumptions with
the system being tested; the results demonstrate that the machinery works end to
end and are not evidence about strategy performance. See
[`backtesting.md`](backtesting.md).

## Pointing it at a different store

```bash
FEATURE_STORE=/tmp/scratch.sqlite AUDIT_LOG=/tmp/audit.jsonl imperalx dashboard
```

Both are ordinary config overrides (`configs/*.yaml` → environment → explicit
overrides), so no tracked file needs editing to run against a scratch store.

## Testing

`tests/dashboard/test_dashboard.py` runs the real application in-process with
Streamlit's `AppTest`. Streamlit code fails at render time rather than import
time, so a wrong attribute name on a page is invisible until someone opens that
tab; the tests render all eight views for real, once against a live pipeline run
and once against a store a paper session has genuinely filled. They also assert
the structural claims above — no execution provider in the context, no live-mode
control anywhere in the tree.
