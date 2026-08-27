# Contributing to ImperalX

## Getting set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/setup_env.py
make check          # lint + typecheck + tests, all offline
```

If `make check` is green you have everything you need. No credentials, no
network, no broker.

---

## The rules that are not negotiable

Most of this document is guidance. These five are conditions of merge.

### 1. The risk engine keeps veto authority

No code path may execute a trade the risk engine rejected. `submit_order`
verifies the approval before delegating; do not override it, do not add a
parameter that skips it, do not add a "force" flag.

If you believe a specific limit is wrong, change the limit in
`configs/risk.yaml` and argue for it in the PR. That is a visible, reviewable,
reversible change. Weakening the gate is not.

### 2. Paper mode stays enforced

Do not add a live-trading path. Do not make `enforce_paper_mode` conditional.
Do not read `paper=` from configuration when constructing an Alpaca client.

### 3. The LLM never authors a number

`max_loss`, `max_profit`, `break_even`, Greeks, quotes, position size and
`risk_approved` are computed from real quotes by the payoff engine. If you add
an LLM call, it goes through `imperalx.agents.narration.narrate`, which applies
the forbidden-field guardrail.

### 4. Failures are loud

`except Exception: pass` is banned. Every external call maps its failure onto
`imperalx.errors`. Degraded data is reported — a `None` never silently becomes a
zero, because a zero looks like a measurement.

### 5. No threshold lives in code

Every limit, weight and cutoff belongs in `configs/`. If you write a number in a
comparison, ask whether a teammate might reasonably want a different one.

---

## Pull requests

Before opening one, check whether an issue template fits what you are doing —
`.github/ISSUE_TEMPLATE/` has one for bugs, one for features, and one for
strategy proposals. The strategy template asks the questions a reviewer will ask
anyway; answering them before writing the module is faster than answering them
after.

Every PR includes:

```
What changed?
Why?
How tested?
Any strategy assumptions?
Any risk implications?
```

**Strategy changes additionally include:**

```
Backtest period:
Dataset:               (synthetic? recorded? which vendor?)
Performance before:
Performance after:
In-sample vs out-of-sample:
Sample size:
Potential overfitting concerns:
```

That last line is not a formality. If you cannot name a way your change might be
fitting noise, you have not looked hard enough — and a reviewer will ask.

### What reviewers check

- Does `make check` pass?
- Are new thresholds in config rather than code?
- Does every new failure mode raise a structured error?
- For a strategy: are there payoff, max-loss and risk tests?
- For a result claim: is the sample size stated, and does it support the claim?
- Does anything weaken a safety control?

---

## Adding a strategy

The full workflow, which is also what the PR template asks about:

1. **Write the hypothesis down first.** One paragraph: what inefficiency, why it
   should exist, what would make it stop working. Put it in the module docstring.
2. Create `src/imperalx/strategies/my_strategy.py` implementing `Strategy`.
3. Add an entry to `configs/strategies.yaml`.
4. Add payoff tests and a max-loss test.
5. Add risk tests — at minimum, that every candidate it produces is
   defined-risk.
6. Backtest it, and compare it against the existing strategies on the same
   window.
7. Check out-of-sample separately. The report does this automatically.
8. Document what you assumed and what you could not measure.
9. Open a PR.

You should not need to modify the risk engine, the execution layer, the
dashboard, the agent graph or the data interfaces. If you find you do, say so in
the PR — either the plugin interface is missing something, or the change belongs
somewhere else.

`docs/strategy_research.md` has a worked example.

---

## Testing standards

- **No test may require credentials or a network connection.** A suite that
  needs an API key is a suite that stops running.
- Test properties, not recorded outputs. `test_put_call_parity_holds_exactly`
  catches a regression that changed the answer consistently;
  `assert price == 3.0335` does not.
- Every strategy gets a payoff test and a max-loss test.
- Anything shared between research and production gets a test asserting the two
  have not diverged — the backtester and the live session run one pipeline and
  one set of exit rules, and a test says so explicitly.
- Dashboard changes run under `pytest tests/dashboard`. Streamlit fails at
  render time, not import time: without an actual render, a broken page is
  invisible until someone opens that tab.
- Every risk rule gets a test that tries to get a trade approved that should not
  be. The risk suite is written adversarially on purpose.
- Reach for `pytest.approx` on floats, and state the tolerance you mean.

---

## Research standards

When you report a result, report:

- the data period,
- **which data** — synthetic, recorded, or live — and if synthetic, say so first,
- the features available at decision time,
- entry and exit assumptions,
- cost and slippage assumptions,
- the sample size,
- in-sample and out-of-sample separately,
- what the result does *not* show.

Statements to avoid, and what to say instead:

| Don't | Do |
|---|---|
| "This strategy is profitable." | "Over 2024-01 to 2025-06 on synthetic data, 45 trades, profit factor 1.41. Not evidence about real markets." |
| "Sharpe of 1.2." | "Sharpe-*like* ratio of 1.2 over 380 daily observations. Options returns are skewed by construction; this is comparable between strategies in this run and nothing more." |
| "Win rate improved to 62%." | "Win rate 62% over 21 trades — the confidence interval spans roughly 40-80%." |

Never promote a strategy because its historical P&L is high. `spec §42` and
`docs/strategy_research.md` describe the promotion path.

---

## Git workflow

```
main         protected; releases only
develop      integration
feature/*    new work
fix/*        bug fixes
research/*   experiments that may never merge
```

No direct commits to `main`. Rebase on `develop` before opening a PR. Keep
commits focused; a commit that changes a threshold and refactors a module is two
commits.

---

## Code style

- `ruff format` and `ruff check` are authoritative; `make format` applies both.
- Type annotations on everything under `src/`. `mypy` must pass.
- Docstrings explain **why**, not what. The what is in the code.
- Comments earn their place by explaining a decision, a trade-off, or a
  non-obvious failure mode. A comment restating the line below it is noise.
- Prefer a raised error to a silent default.

---

## What not to do

- Do not automate strategy promotion. The feedback layer recommends; a human
  approves via PR (`spec §47`). An agent that rewrites its own risk rules in
  response to recent losses is not learning, it is drifting — and the thing that
  would have caught the drift is the thing that changed.
- Do not commit `.env`, credentials, or generated artifacts.
- Do not add a dependency to the core for a feature only one path needs. Make it
  an optional extra and import it lazily.
- Do not tune a threshold until a backtest looks good. That is fitting the
  threshold to the sample.
