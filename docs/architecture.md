# Architecture

## The one-sentence version

ImperalX is a deterministic decision pipeline with a risk gate at the end, and
an agent layer wrapped around it that adds orchestration and nothing else.

Everything below follows from that sentence.

---

## Where the logic lives

The whole system's decision logic is in one file:
[`src/imperalx/pipeline.py`](../src/imperalx/pipeline.py). Plain synchronous
Python. No LLM. No broker. No framework.

```
events → regime → volatility → chain → candidates → scoring
       → selection (or NO_TRADE) → RISK GATE → approved trade (or veto)
```

Three things follow from keeping it there, and each one is load-bearing:

**The backtester and the live paper loop run the same code.** Not equivalent
code — the same `ResearchPipeline.run`. A strategy cannot behave one way in
research and another in production, because there is only one implementation.

**Every stage is testable without mocking an agent framework.** The 377-test
suite runs in four seconds because most of it calls functions, not graphs.

**The multi-agent layer becomes what it should be.** Orchestration around this
loop, rather than the place the logic quietly ended up. `TradingGraph` and
`ResearchPipeline` are asserted in
[`tests/unit/test_agents.py`](../tests/unit/test_agents.py) to reach the same
decision on the same inputs.

---

## Layer by layer

### Configuration — `config.py`

Layered and typed. `default.yaml` → `<env>.yaml` → `risk.yaml` +
`strategies.yaml` → environment variables → explicit overrides. Each layer is
deep-merged and the result is validated into frozen Pydantic models with
`extra="forbid"`, so a typo in a config key is a startup error.

`enforce_paper_mode` lives here and is called from every CLI entry point and
every execution provider constructor.

**Why frozen:** an agent that could mutate configuration mid-run would make
every audit record unverifiable.

### Data — `data/`

`DataProvider` is the seam. Two implementations:

- `FixtureDataProvider` — deterministic, offline, credential-free. Reads bar
  fixtures if present, otherwise generates a simulated market with
  `SyntheticMarket`.
- `AlpacaDataProvider` — real chains and bars from Alpaca.

Every method takes an explicit `asof`, and every implementation filters to it.
That is the look-ahead guard, and it is structural: a strategy cannot see
tomorrow's bar because the bar is not in the object it is given.

`FeatureStore` (SQLite) holds point-in-time feature snapshots, the trade journal
and per-regime strategy statistics. SQLite rather than Postgres because the
research dataset is small, single-writer, and must work on a laptop with nothing
running.

### Events — `events/`

Pluggable detectors (earnings, macro) behind a composite. Importance is computed
from proximity, confirmation status and the underlying's own historical move
distribution — never authored by a model.

The design decision worth noting: `EventScan` carries `failures` explicitly. A
detector outage produces an incomplete scan, not an empty one. Trading on "no
events found" when the earnings feed was down is exactly the kind of quiet
wrongness this project exists to avoid.

### Regime — `regime/`

Four independent dimensions, from explicit rules:

| Dimension | Signal | Why this one |
|---|---|---|
| trend | ATR-normalised MA spread, confirmed by log-price slope | ATR normalisation makes one threshold work for a 12%-vol index and a 60%-vol single name |
| volatility | percentile of realized vol within its own trailing history | 25% vol is high for an index and low for a biotech; a fixed cutoff mislabels both |
| market_condition | ADX **and** Kaufman efficiency ratio must agree | requiring agreement makes `trending` mean something; disagreement gives `transitional`, which is the honest answer more often |
| event | supplied by the event layer | not re-derived |

Confidence is the mean of the per-dimension confidences, so a day where every
signal is marginal is reported as low-confidence, and the scorer's `regime_fit`
term is discounted accordingly.

**Deterministic on purpose.** Every regime-conditional performance statistic in
the research layer depends on the same day being labelled the same way on every
run.

### Volatility — `volatility/`

Realized (four estimators), implied (vega-weighted ATM, inverted from mid when
the provider omits it), expected move, term structure, skew.

The policy that matters: a reading that cannot be computed comes back `None` and
is recorded in `VolatilityState.notes`. **A `None` never becomes a zero.** A zero
looks like a measurement.

### Options — `options/`

`greeks.py` is the only place theoretical values are produced — Black-Scholes,
Greeks in trader units, IV inversion with an identifiability guard that returns
`None` where vega collapses rather than inventing a number.

`chain.py` selects expirations and strikes. `liquidity.py` *measures*; the risk
engine *decides*. `quotes.py` models fills, and is shared by the backtester, the
simulator and the live limit-price logic — a divergence between them would be
very hard to detect and very easy to introduce.

### Strategies — `strategies/`

`Strategy` ABC + registry. Five plugins: long straddle, long strangle, bull call
spread, bear put spread, defined-risk range (iron condor).

Every candidate's numbers come from `analyze_payoff`, which walks the actual
legs. `is_defined_risk` is *derived from the payoff curve's tail slope and net
leg quantities*, not declared by the plugin — a plugin cannot claim defined risk
it does not have.

Edge is estimated the same way for every strategy
([`edge.py`](../src/imperalx/strategies/edge.py)): integrate the structure's
expiration payoff against a lognormal terminal distribution parameterised by our
forecast volatility, subtract the entry cost, normalise by notional. That shared
basis is what makes a straddle's edge comparable to a vertical's.

### Scoring — `scoring/`

Six configurable dimensions, blended. Two design choices:

**Absolute, not relative.** Normalising against the current candidate set would
guarantee the best candidate always scores near 1.0 — even on a day when every
candidate is terrible. That would destroy `NO_TRADE`.

**Score and confidence are separate numbers.** A candidate can look excellent and
be untrustworthy (thin history, degraded data, poor liquidity). Collapsing them
would hide exactly the case worth catching.

`StrategySelector` nominates one candidate or returns `NO_TRADE`. It never
approves.

### Risk — `risk/`

The gate. Deterministic, no I/O, no LLM, no randomness.

It re-derives what it gates on rather than trusting upstream. That redundancy is
the point: the scorer and the plugins are the components most likely to be
modified by someone tuning for performance.

**Failure is rejection.** If the engine raises, the result is a rejection with
the error recorded — never an approval, and never an exception a caller might
read as "no objection".

See [`risk_management.md`](risk_management.md).

### Execution — `execution/`

Four providers behind one interface: Alpaca REST, Alpaca MCP, Alpaca CLI, and an
in-process simulator.

`submit_order` is a template method:

```python
def submit_order(self, request, risk_decision):
    decision = assert_approved(risk_decision)  # raises on veto or None
    if request.quantity > decision.max_position_size:
        raise ExecutionError(...)  # cannot exceed authorisation
    return self._submit(request)  # subclasses implement this
```

Subclasses implement `_submit`. They cannot skip the gate, and a test
(`test_a_subclass_cannot_skip_the_gate`) asserts it.

### Backtesting — `backtesting/`

Walk-forward, one trading day at a time, running the same pipeline. In-sample
and out-of-sample are reported separately — the gap between them is the most
informative number a backtest produces, and blending them buries it.

See [`backtesting.md`](backtesting.md) for what the results can and cannot show.

### Agents and orchestration — `agents/`, `orchestration/`

Eight agents, one pipeline stage each. LangGraph when installed; a
`SequentialGraph` with identical routing when not.

That fallback is not a convenience. It is the clearest possible statement of
where the logic lives: if swapping the orchestration framework changed a single
decision, the logic would be in the framework.

See [`agent_design.md`](agent_design.md).

---

## The data flow, concretely

One `imperalx strategy evaluate --symbol AMZN --asof 2025-01-20`:

```
1. CompositeEventDetector.scan()
     → earnings 2025-02-10, importance 0.66
2. provider.get_bars() + get_option_chain()
     → 400 bars ≤ asof, 974 contracts
3. VolatilityEngine.analyze()
     → RV 31.6%, IV 24.6%, IV/RV 0.78, expected move 4.96%, put skew
4. DeterministicRegimeClassifier.classify()
     → bullish|normal|transitional|normal, confidence 0.69
5. ChainAnalyzer.build_view()
     → 2025-02-21 (32d, covers the event), 25 calls / 25 puts
6. each Strategy.supports() then .generate_candidates()
     → 10 candidates: 7 strangles, 3 bull call spreads
       (straddle declined: needs a bigger edge; condor declined: IV not rich)
7. StrategyScorer.score_all()
     → best 0.830, all six components recorded per candidate
8. StrategySelector.select()
     → SELECT long_strangle, 374.5C / 346.5P
9. RiskEngine.evaluate()
     → APPROVED, 1 contract, 18/18 checks passed
```

Every one of those nine steps writes an audit entry.

---

## The audit log

Append-only JSONL. One `run_id` per pipeline execution, monotonic `seq` within
it. Secrets are redacted before writing.

This is what makes a decision reproducible after the fact: not a summary of what
happened, but the structured record each stage produced. It is what the
dashboard's Trade Audit view reads, and what a judge or a teammate can inspect
without re-running anything.

---

## What is deliberately absent

- **No live trading.** Not a mode, not a flag — no code path.
- **No automatic strategy promotion.** The feedback layer recommends; a human
  approves via PR.
- **No agent self-modification.** An agent that rewrites its own risk rules in
  response to recent losses is not learning, it is drifting, and the drift is
  invisible because the thing that would have caught it is the thing that
  changed.
- **No Postgres.** SQLite is enough, and requires nothing running.
- **No required LLM.** `LLM_DISABLED=true` loses narration and changes no number.
