# Strategy research

## The five shipped strategies

Each is a hypothesis about a specific inefficiency, with an explicit statement of
when it fails. That failure statement is the useful half — a strategy whose
author cannot say when it loses has not been thought through.

### Long straddle — buy the ATM call and put

**Thesis.** Realized movement will exceed the movement the market is charging for.

**Fails when:**
- *IV crush.* IV rises into earnings and collapses the morning after. The trade
  can be right about the move and still lose. Guarded by `max_iv_rv_ratio: 1.35`.
- *Theta.* It bleeds every day the move does not arrive.
- *Cost.* An ATM straddle at 9% of spot needs a ~9% move to break even. Capped by
  `max_debit_pct_of_spot`.

**The hurdle it must clear** is the *mean absolute* move (`sigma·sqrt(T)·sqrt(2/π)`,
about 0.8σ), not the 1-sigma move. Using 1σ would flatter every long-premium
structure.

### Long strangle — buy an OTM call and an OTM put

**Thesis.** The same volatility view, expressed more cheaply.

**The trade-off, precisely:** cheaper, so a smaller loss if nothing happens and a
larger percentage return on a big move — in exchange for break-evens that are
further out, so it needs a *bigger* move to make anything at all.

Which is better is not a matter of taste. It depends on the shape of the forecast
distribution, and the shared edge model answers it numerically: both structures
are integrated against the same forecast, so they land in the same ranking on the
same basis.

**Skew matters here and does not for a straddle.** A 30-delta put and a 30-delta
call are not equidistant from spot in an equity name. The plugin resolves both
wings from actual chain deltas, prices each at its own skewed IV, and records the
resulting asymmetry in `metadata["wing_asymmetry_pct"]`.

### Bull call spread / bear put spread

**Thesis.** Moderate directional move by expiration.

**Why not just buy the option?** A long call is two bets: that price rises *and*
that IV does not fall. Selling the upper strike cuts the debit, cuts theta, and
brings net vega close to zero. What you give up is everything past the short
strike — which, for a *moderate* directional view (the only kind a regime
classifier can honestly support), you were never going to be paid for anyway.

**An asymmetry worth knowing:** because of the equity put skew, the put you buy
in a bear put spread is relatively more expensive *and* so is the put you sell.
Selling the lower strike therefore finances a larger share than the call-side
mirror does, so bear put spreads tend to price at a better debit-to-width than
bull call spreads of the same delta. That is a structural feature of the skew, not
an edge, and the shared edge model prices both from the chain's own quotes so
neither is flattered.

Restricted to their own trend regime in `configs/strategies.yaml`. Bought in the
wrong regime, a spread is just an expensive way to be wrong, and the drift
assumption in the edge model would be actively misleading.

### Defined-risk range — an iron condor

**Thesis.** IV is rich relative to realized, the market is range-bound, and
premium sold inside the expected range is overpaid for.

**The wings are non-negotiable.** No uncontrolled naked selling (spec §15), and
that is enforced in three independent places rather than by convention:

1. the plugin always builds four legs and refuses to emit a candidate if a wing
   cannot be filled;
2. `analyze_payoff` derives `is_defined_risk` from the payoff curve's tail slope
   and net leg quantities, so an unhedged short would be detected even if a
   future edit introduced one;
3. the risk engine vetoes `is_defined_risk=False` outright.

A short-premium strategy's failure mode is that it wins small many times and
loses large once. Defined risk converts "loses large once" into a number the
position sizer can work with.

**Declines to trade when:**
- premium is not rich (`min_iv_rv_ratio: 1.20`) — selling cheap volatility is the
  worst trade in the book;
- an event is on the calendar. Elevated pre-event IV looks like an opportunity
  and is usually a fair price for a gap the range assumption cannot survive.

It therefore trades rarely under the default configuration, and its historical
statistics will stay thin. That is intended.

---

## How edge is estimated

Every strategy uses the same method, which is what makes their scores comparable:

> The market prices these contracts using **implied** volatility.
> We hold a different forecast of the terminal distribution.
> Edge is the expected payoff under *our* forecast, minus what we paid.

Concretely: terminal price is modelled lognormal with forecast volatility
(`0.7 × realized + 0.3 × implied`) and a regime-implied drift; the structure's
expiration payoff is integrated against that density on a 1201-point grid; entry
cost (fills and fees, not mids) is subtracted; the result is normalised by
notional.

**What this is not.** A model estimate, not a measurement. It inherits the
lognormal assumption, which is wrong in the left tail and *especially* wrong
across a binary event — precisely where a straddle lives.

Which is why `expected_edge` carries a weight of 0.30 rather than 1.0, why the
risk engine gates on it independently, and why a positive number is a reason to
*consider* a trade rather than a reason to take one.

**Why forecast volatility is weighted toward realized:** implied is what we are
trading against. Forecasting with implied would make every edge estimate
mechanically zero.

**Why the regime drift is small:** it is scaled to a fraction of forecast
volatility (`strength = 0.35`, roughly a 0.35 Sharpe of assumed drift), not set
as a fixed percentage. Large enough to matter, modest enough that directional
strategies cannot manufacture edge out of it.

---

## Adding a strategy

### 1. Write the hypothesis first

One paragraph, in the module docstring, answering:

- What inefficiency? Why should it exist?
- Who is on the other side, and why are they willing to be?
- What would make it stop working?

If you cannot answer the second question, you are probably describing a
statistical artefact.

### 2. Implement `Strategy`

```python
class MyStrategy(Strategy):
    key = "my_strategy"
    direction = "neutral"

    def name(self) -> str:
        return self.key

    def supports(self, market_state: MarketState) -> bool:
        # Cheap, side-effect-free. Check the regime filter AND any hard data
        # requirement. A strategy that needs IV must say so here, not crash later.
        if not market_state.has_chain or not self.regime_allows(market_state):
            return False
        return market_state.volatility.realized_volatility is not None

    def generate_candidates(self, context: StrategyContext) -> list[StrategyCandidate]:
        view = context.chain_view
        contract = view.atm_call()
        if contract is None or not contract.is_quoted:
            return []  # declining is a valid answer

        legs = [self.build_leg(contract, OrderSide.BUY, 1)]
        fees = self.fees_for_structure(len(legs))
        edge = estimate_edge(legs, context.spot, forecast_vol, view.dte, fees=fees)

        return [
            build_candidate(
                strategy=self.key,
                symbol=context.market_state.symbol,
                asof=context.market_state.asof,
                expiration=view.expiration,
                direction=self.direction,
                legs=legs,
                spot=context.spot,
                regime=context.market_state.regime,
                fees=fees,
                expected_edge=edge.expected_edge,
                liquidity_score=...,
                regime_fit_score=self.regime_fit(...),
            )
        ]

    def estimate_payoff(self, candidate): ...
    def estimate_risk(self, candidate): ...
    def score(self, candidate, market_state):
        return candidate.expected_edge
```

Notes that save time:

- **`build_leg` prices at the estimated fill, never at mid.** A candidate's
  `max_loss` must reflect what entering it would actually cost.
- **You never set `max_loss`, `max_profit` or `break_evens`.** `build_candidate`
  computes them from the legs. There is no parameter for them.
- **Returning `[]` is a real statement** — "nothing here for me right now" — not
  a failure.

### 3. Register it

```yaml
my_strategy:
  enabled: true
  module: imperalx.strategies.my_strategy
  class: MyStrategy
  thesis: "One sentence a reviewer can disagree with."
  params:
    target_dte: 30
    my_threshold: 0.25
  regimes:
    volatility: [low, normal]
    trend: []                 # empty = no constraint on this dimension
    market_condition: []
    event: [normal]
```

Every tunable number goes in `params`. If you write a threshold in the module,
ask whether a teammate might reasonably want a different one.

### 4. Test it

Minimum, per `CONTRIBUTING.md`:

```python
def test_payoff(...):       # hand-computed max loss, max profit, break-even
def test_max_loss(...):     # max_loss equals what you think it equals
def test_defined_risk(...): # every candidate it produces is defined-risk
def test_declines_when_(...): # the specific condition it should refuse
```

`tests/unit/test_strategies.py` already applies the cross-cutting checks to every
registered strategy automatically — defined risk, real quotes, leg count, the
interface. You only need the ones specific to yours.

### 5. Backtest and compare

```bash
imperalx backtest --env backtest --every 3
```

Compare against the existing strategies **on the same window**, and read the
in-sample / out-of-sample columns separately.

---

## Promotion

```
hypothesis → feature definition → historical test → out-of-sample test
          → cost/slippage test → risk test → registration → paper validation
```

**Never promote a strategy because its historical P&L is high.** With five
strategies, several parameter ladders each, and a few hundred decisions, some
combination will look good by chance. The defences:

- historical performance is **shrunk toward a prior** in the scorer — three wins
  do not produce a 1.0;
- the research layer refuses to report a finding below 15 trades;
- in-sample and out-of-sample are always reported separately;
- `feedback/evaluator.py` produces **advisory recommendations only**. A human
  approves changes via PR (spec §47).

The last one is worth defending. An agent that rewrites its own strategy
selection in response to recent losses is not learning, it is drifting — and the
drift is invisible, because the thing that would have caught it is the thing
that changed. Reproducibility requires that the rules at time T are knowable from
the repository at time T.

---

## Questions the research layer can answer

```bash
imperalx research stats        # per-strategy, per-regime, with sample sizes
imperalx research recommend    # advisory findings, applied to nothing
```

- Which strategy performed best under which regime? (`by_regime_dimension`)
- Is the expected-move forecast biased? (`forecast_calibration`)
- **Does a higher strategy score actually predict a better outcome?**
  (`score_calibration`)

That last one is the most important and the most often skipped. If score does not
order outcomes, the scorer is decorative and every threshold built on it is
arbitrary. `score_calibration` splits trades into score buckets and compares
average P&L directly — and says so when the buckets do not separate.
