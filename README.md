# ImperalX

<!-- Replace OWNER with the GitHub org/user once the repo is pushed; the same
     placeholder appears in .github/ISSUE_TEMPLATE/config.yml. -->
[![CI](https://github.com/OWNER/imperalx/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/imperalx/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)
[![Checked with mypy](https://img.shields.io/badge/types-mypy-2a6db2.svg)](https://mypy-lang.org/)
[![Paper trading only](https://img.shields.io/badge/trading-paper%20only-yellow.svg)](#paper-mode-enforcement)

**Regime-aware, risk-gated options research and paper-trading platform.**

ImperalX detects market events and classifies market regimes, measures
volatility and options-market conditions, generates several candidate option
structures, scores them on one comparable scale, and puts every one of them
through a deterministic risk engine that holds veto authority. Only what
survives reaches Alpaca paper trading.

> **Paper trading only.** Live trading is not implemented. There is no
> configuration flag, environment variable or override that produces a live
> execution path — see [Paper-mode enforcement](#paper-mode-enforcement).

---

## What this is, and what it is not

The multi-agent layer is not the product. The product is **regime-aware,
risk-aware options strategy selection**; the agents automate the loop around it.

Three consequences shape the whole codebase:

**`NO_TRADE` is a first-class outcome.** Run the smoke test and roughly 70% of
decisions are refusals. A system that always finds something to trade is
rationalising, not selecting.

**The risk engine cannot be overridden.** Not by an LLM, not by an agent, not by
the dashboard, not by a config flag. `ExecutionProvider.submit_order` verifies a
risk approval before delegating to any provider, and a subclass cannot skip it.

**The LLM never touches a number.** `max_loss`, `max_profit`, `break_even`,
Greeks, quotes and position size are computed from real quotes by the payoff
engine. A model response containing any of those fields is rejected before it
reaches anything.

---

## Quick start

```bash
git clone <repo>
cd imperalx

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e ".[dev]"            # core + tooling; no broker or LLM needed
python scripts/setup_env.py        # creates .env, checks prerequisites
```

Then:

```bash
imperalx doctor
```

```
Check                  Status   Detail
Python                 PASS     3.11.15
Dependencies (core)    PASS     all present
Optional: alpaca-py    SKIP     not installed (only needed for that path)
Configuration          PASS     env 'default' loaded and validated
Strategy registry      PASS     5 loaded
Alpaca credentials     SKIP     not set — the quant core, backtester and tests all run without them
Paper mode             PASS     enforced (execution.mode=paper, ALPACA_PAPER=True)
Data provider          PASS     fixture: fixture+synthetic
```

**No credentials are required** to run the quant engines, the strategy library,
the backtester, the risk engine, the agent graph or the full test suite.

Try it:

```bash
pytest                                                   # 377 tests, ~4 seconds
python scripts/smoke_test.py                             # all three decision paths
imperalx strategy evaluate --symbol AMZN --env backtest --asof 2025-01-20 --why
imperalx backtest --env backtest --symbols SPY,QQQ,AAPL --every 3
```

---

## Architecture

```
                          IMPERALX
                             │
                    ┌────────▼────────┐
                    │  Market + Event │   data/  events/
                    │      Data       │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │  Regime Engine  │   regime/     deterministic, 4 dimensions
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ Volatility      │   volatility/ RV, IV, expected move,
                    │ Engine          │               term structure, skew
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ Options         │   options/    expiration + strike
                    │ Analyzer        │               selection, liquidity
                    └────────┬────────┘
                             ▼
                ┌─────────────────────────┐
                │ Strategy Candidates     │  strategies/  5 plugins, registry
                └────────────┬────────────┘
                             ▼
                ┌─────────────────────────┐
                │ Scoring + Selection     │  scoring/  6 weighted dimensions
                └────────────┬────────────┘             → SELECT or NO_TRADE
                             ▼
                ╔═════════════════════════╗
                ║   RISK ENGINE           ║  risk/     deterministic
                ║   VETO AUTHORITY        ║            APPROVE / REJECT
                ╚════════════┬════════════╝
                             ▼
                ┌─────────────────────────┐
                │ Execution Adapter       │  execution/  API | MCP | CLI | simulator
                └────────────┬────────────┘
                             ▼
                      Alpaca Paper
                             ▼
                ┌─────────────────────────┐
                │ Portfolio + P&L         │  portfolio/
                └────────────┬────────────┘
                             ▼
                ┌─────────────────────────┐
                │ Feedback / Research     │  feedback/  recommends, never applies
                └─────────────────────────┘
```

The deterministic core of that diagram is
[`pipeline.py`](src/imperalx/pipeline.py) — plain synchronous code with no LLM
and no broker. **The backtester and the live paper loop run the same pipeline**,
so research results and production behaviour cannot silently diverge. The agent
graph orchestrates it; deleting the agent layer would change no quantitative
behaviour, and a test asserts exactly that.

See [`docs/architecture.md`](docs/architecture.md).

---

## Installation

| What you want to do | Install |
|---|---|
| Quant core, backtester, risk engine, tests | `pip install -e ".[dev]"` |
| Alpaca paper trading | `pip install -e ".[alpaca,dev]"` |
| LangGraph + LLM narration | `pip install -e ".[llm]"` |
| Dashboard | `pip install -e ".[dashboard]"` |
| Everything | `pip install -e ".[all]"` |

Python 3.11+.

---

## Environment variables

Copy `.env.example` to `.env`. **Never commit `.env`** — it is in `.gitignore`.

| Variable | Purpose |
|---|---|
| `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` | Paper credentials. Optional. |
| `ALPACA_PAPER` | Must be `true`. Startup fails otherwise. |
| `ALPACA_BASE_URL` | Must be a paper endpoint. Verified at startup. |
| `OPENAI_API_KEY` | Optional. Narration only. |
| `LLM_DISABLED` | `true` runs with a deterministic stub. Nothing quantitative changes. |
| `EXECUTION_MODE` | `paper` or `backtest`. `live` is not a valid value. |
| `EXECUTION_PROVIDER` | `simulator` \| `alpaca_api` \| `alpaca_mcp` \| `alpaca_cli` |
| `MAX_RISK_PER_TRADE`, `MAX_PORTFOLIO_EXPOSURE`, `MAX_DRAWDOWN`, `MIN_STRATEGY_SCORE` | Override the YAML risk limits. |

Configuration layers, later winning:
`configs/default.yaml` → `configs/<env>.yaml` → `configs/risk.yaml` +
`configs/strategies.yaml` → environment variables.

Every layer is validated into a typed model, so a typo in a config key is a
startup error rather than a silent default.

---

## Paper-mode enforcement

`enforce_paper_mode` runs at every CLI entry point and in every execution
provider's constructor. It fails hard unless:

* `execution.mode` is `paper` or `backtest` (`live` is not a valid value — the
  type system rejects it);
* `ALPACA_PAPER` is true;
* `ALPACA_BASE_URL` points at a known paper endpoint.

The `TradingClient` is constructed with `paper=True` hard-coded, not read from
config. The one "override" environment variable exists **only to raise an
error** — there is no live path for it to unlock.

Tested in [`tests/unit/test_config_safety.py`](tests/unit/test_config_safety.py).

---

## Alpaca setup

See [`docs/alpaca_setup.md`](docs/alpaca_setup.md), then:

```bash
python scripts/verify_alpaca.py --env paper
```

Read-only. It checks credentials, paper mode, account reachability, options
approval level, market data, chains, positions and the order endpoint. It places
no orders.

To submit one real paper order, with a typed confirmation prompt:

```bash
python scripts/test_paper_order.py --symbol SPY --provider alpaca_api
```

MCP and CLI setup: [`docs/mcp_setup.md`](docs/mcp_setup.md),
[`docs/cli_setup.md`](docs/cli_setup.md). The live paper loop is documented in
[`docs/paper_trading.md`](docs/paper_trading.md) and the dashboard in
[`docs/dashboard.md`](docs/dashboard.md).

---

## Running backtests

```bash
imperalx backtest --env backtest --symbols SPY,QQQ,AAPL,MSFT,NVDA --every 3
```

Writes `backtest_report.md`, `strategy_comparison.csv`, `trades.csv` and
`strategy_comparison.png` to `artifacts/backtest/`.

> **The bundled data is synthetic.** Historical option chains are a licensed
> product this repository does not ship, so the default provider generates a
> deterministic simulated market. Results from it demonstrate that the machinery
> works end to end — regimes classify, candidates generate, risk gates, positions
> close, P&L accumulates. **They are not evidence about strategy performance in
> real markets**, and every generated report says so on its first line.
>
> [`docs/backtesting.md`](docs/backtesting.md) explains what would make them
> evidence.

---

## Running paper trading

```bash
imperalx paper status                    # account, positions, open orders
imperalx paper run --env paper           # DRY RUN by default
imperalx paper run --env paper --execute # actually submits to the paper account
imperalx paper reconcile                 # compare local state against the broker
```

`paper run` is a dry run unless you pass `--execute`. In dry-run mode the full
pipeline executes, the risk gate decides, the order is built and printed, and
nothing is submitted.

---

## Adding a strategy

A new strategy is **one module plus one YAML block**. No change to the risk
engine, the execution layer, the dashboard, the agent graph or the data
interfaces — the plugin never sees any of them.

1. Create `src/imperalx/strategies/my_strategy.py` implementing `Strategy`
   (`name`, `supports`, `generate_candidates`, `estimate_payoff`,
   `estimate_risk`, `score`).
2. Add an entry to `configs/strategies.yaml` with `module`, `class`, `thesis`,
   `params` and `regimes`.
3. Add payoff and max-loss tests.
4. Add risk tests.
5. Compare it against the existing strategies in a backtest.
6. Document your assumptions and open a PR.

Full walkthrough with a worked example:
[`docs/strategy_research.md`](docs/strategy_research.md).

The property is tested directly — `test_adding_a_strategy_needs_no_engine_change`
registers a new plugin through configuration alone and runs it through the
unmodified scorer and risk engine.

---

## Adding an agent

Agents live in `src/imperalx/agents/` and implement `Agent` with a `writes`
tuple declaring which state keys they own. Wire the node into
`orchestration/graph.py`. Two agents may not write the same key — the graph
constructor rejects it.

See [`docs/agent_design.md`](docs/agent_design.md).

---

## The risk engine

```bash
imperalx risk check          # every limit currently in force
```

Deterministic: no LLM, no randomness, no I/O. Same inputs, same verdict, always.

It re-derives everything it gates on rather than trusting upstream — the scorer
and the plugins are the components most likely to be tuned for performance, and
the gate must not inherit their bugs.

Checks, in order: defined risk → naked shorts → leg count → DTE window →
expiry vs event → strategy score → confidence → expected edge → cost/reward →
liquidity → drawdown ladder → daily loss limit → portfolio exposure →
concentration (symbol, strategy, sector, event) → position sizing → exposure
re-checked at the authorised size.

**Failure is rejection.** If the engine itself raises, the result is a rejection
with the error recorded — never an approval, and never an exception a caller
might read as "no objection".

[`docs/risk_management.md`](docs/risk_management.md).

---

## Testing

```bash
pytest                       # 377 tests, ~4s, no credentials
pytest tests/risk -v         # the veto suite
ruff check src tests
ruff format --check src tests
mypy
```

No test requires an API key, a network connection or a broker. A test suite that
needs credentials is a test suite that stops running.

---

## Developer CLI

```bash
imperalx doctor                      # prerequisites
imperalx config check --env paper    # effective configuration
imperalx strategy list               # registry, including failed plugins
imperalx strategy evaluate --symbol SPY --why
imperalx data fetch --symbol SPY
imperalx data chain --symbol SPY
imperalx research scan               # the whole universe
imperalx research stats              # trade-journal statistics
imperalx research recommend          # advisory only
imperalx risk check
imperalx backtest
imperalx paper status | run | reconcile
imperalx paper session --cycles 5    # the live paper loop
imperalx paper positions
imperalx alpaca verify
imperalx dashboard
```

Every command supports `--help` and most support `--json`.

---

## Git workflow

Branches: `main`, `develop`, `feature/*`, `fix/*`, `research/*`.
No direct commits to `main`. See [`docs/team_workflow.md`](docs/team_workflow.md)
and `CONTRIBUTING.md` — including what a strategy PR must contain.

---

## Hackathon demo

The whole argument, scripted and narrated — no credentials, no network, no
orders leaving the process:

```bash
python scripts/demo.py              # six acts, ~60s
python scripts/demo.py --quick      # skip the paper session
```

It ends non-zero if any of the three decision paths was never reached, so a
demo that silently stopped vetoing fails rather than looking impressive.

Or run the pieces by hand:

```bash
# 1. The system finds and approves a trade
imperalx strategy evaluate --symbol AMZN --env backtest --asof 2025-01-20 --why

# 2. The system declines — NO_TRADE
imperalx strategy evaluate --symbol SPY --env backtest --asof 2025-02-14 --why

# 3. Every decision path is reachable
python scripts/smoke_test.py

# 4. Measured performance with honest caveats
imperalx backtest --env backtest --symbols SPY,QQQ,AAPL,MSFT,NVDA --every 3

# 5. The dashboard
imperalx dashboard
```

Steps 2 and 3 matter as much as step 1. They are what distinguishes this from a
bot that trades because it was switched on.

---

## Repository layout

```
configs/         all thresholds, weights and limits — no constant is in code
src/imperalx/
  config.py      typed layered configuration + paper-mode enforcement
  pipeline.py    the deterministic decision loop
  data/          providers, schemas, cache, feature store, synthetic generator
  events/        earnings + macro detection
  regime/        deterministic 4-dimension classifier
  volatility/    RV, IV, expected move, term structure, skew
  options/       Black-Scholes, chain analysis, liquidity, fill modelling
  strategies/    plugin interface, registry, 5 strategies, edge model
  scoring/       weighted scorer, selector, NO_TRADE
  risk/          limits, sizing, exposure, drawdown, the veto
  execution/     API | MCP | CLI | simulator, order builder, reconciliation
  backtesting/   walk-forward engine, costs, metrics, reports
  portfolio/     positions, P&L, attribution, exposure
  feedback/      trade journal, statistics, advisory evaluator
  agents/        eight agents, one pipeline stage each
  orchestration/ LangGraph (or a sequential fallback), state, routing
  llm/           provider abstraction, prompts, forbidden-field guardrail
  cli/           the developer CLI
tests/           377 tests: unit, risk, execution, backtesting, integration
docs/            architecture, strategies, risk, setup, backtesting,
                 paper trading, dashboard, workflow
scripts/         setup, verification, smoke test, backtest runner
dashboard/       Streamlit, read-only (components/ + pages/)
```

---

## Honest limitations

Stated here rather than buried, because a research platform that oversells
itself is worse than no platform:

- **The bundled market data is synthetic.** No result from it is evidence about
  real markets.
- **Fill modelling is optimistic.** It assumes a fixed fraction of the spread is
  crossed and that quotes do not move between decision and execution.
- **Early assignment is not modelled.** American-style short legs can be
  assigned before expiration; nothing here simulates that.
- **The edge model assumes a lognormal terminal distribution.** That is wrong in
  the left tail and especially wrong across a binary event — which is precisely
  where a straddle lives. It is why `expected_edge` carries a weight of 0.30 and
  not 1.0, and why the risk engine gates independently of it.
- **Regime-conditional statistics need sample sizes this project has not yet
  accumulated.** The research layer refuses to report a finding below 15 trades
  rather than reporting one quietly.
- **`defined_risk_range` rarely trades** under the default configuration: it
  requires rich premium, a range-bound regime and no material event. That is
  intended, and it means its historical statistics will stay thin.

---

## License

MIT — see [`LICENSE`](LICENSE).
