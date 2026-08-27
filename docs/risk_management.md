# Risk management

## The invariant

**A rejected trade never reaches the execution layer.**

Everything in this document exists to make that sentence true structurally
rather than procedurally — enforced by the shape of the code, not by everyone
remembering to check.

Four mechanisms, independently sufficient:

1. `RiskDecision` is frozen. Nothing can flip `approved` after the fact.
2. `RiskDecision.__post_init__` forces `max_position_size = 0` on any rejection.
   A caller that ignores `approved` and reads the size still cannot trade.
3. `ExecutionProvider.submit_order` is a template method that calls
   `assert_approved` before delegating to `_submit`. Subclasses implement
   `_submit` and therefore cannot skip the check.
4. A missing decision is treated exactly like a rejection. There is no
   "no risk check was run" path to execution.

All four are tested in [`tests/risk/`](../tests/risk/) and
[`tests/execution/`](../tests/execution/).

---

## Why the risk engine is deterministic

No LLM. No randomness. No network call. No I/O.

Same candidate and same portfolio state, same verdict, always. That buys three
things:

- a rejection can be **reproduced** and argued with;
- an approval can be **replayed** in a test;
- the gate cannot be affected by a model outage, a rate limit, or a prompt
  change.

A gate whose behaviour depends on a language model is not a gate.

---

## Why it re-checks what upstream already checked

The scorer applies score and confidence thresholds during selection. The strategy
plugin claims defined risk. The options analyzer measured liquidity. The risk
engine checks all three again, from the candidate's own legs.

That redundancy is deliberate. The scorer and the plugins are the components most
likely to be modified by someone tuning for performance, and a gate that trusts
them inherits their bugs. The gate is the one place in the system that should be
boring, slow to change, and paranoid.

---

## What is checked, in order

Every check runs regardless of earlier failures — a trade blocked for four
reasons is a more useful audit record than one blocked for the first reason
found.

### Structural (`risk/limits.py`)

| Check | Rule | Why |
|---|---|---|
| `defined_risk` | payoff curve must have bounded loss | derived from the curve, not claimed by the plugin |
| `naked_short_options` | net short quantity per right must be ≤ 0 | strike ordering is irrelevant; being *net short* is what is unbounded |
| `max_legs` | ≤ 4 | Alpaca's `mleg` order class supports four |
| `dte_window` | 5–75 days | below 5, gamma and assignment risk are unmanageable |
| `expiry_before_event` | expiration must not precede a known event | otherwise the position expires before the thesis resolves |
| `multiple_expirations` | single expiration only | the order builder submits single-expiration structures |

### Quality (`risk/limits.py`)

| Check | Default | Why |
|---|---|---|
| `min_strategy_score` | 0.65 | the risk engine's independent re-check of the scorer |
| `min_confidence` | 0.55 | a good-looking score on thin data is not a reason to trade |
| `expected_edge` | > 0 | a model that expects to lose money is not a reason to trade |
| `cost_to_max_profit` | max_loss / max_profit ≤ 0.80 | requires ≥ 1.25:1 reward-to-risk on any capped structure |

### Liquidity (`risk/liquidity.py`)

Four independent rejections, because they fail in different ways:

- **structure score** ≥ 0.45 — the composite read
- **spread** ≤ 10% — the cost you pay twice
- **open interest** ≥ 100 — whether a market exists at all
- **minimum bid** ≥ 0.05 — *you cannot exit a contract with no bid*

Plus a size cap: no leg may exceed 2% of its own open interest. That one catches
the position that is fine against account equity and enormous relative to the
contract's actual market.

The structure score is the **minimum** leg score, not the average. A four-leg
condor with three perfect legs and one untradeable one is an untradeable condor;
averaging would let the bad leg hide.

### Drawdown (`risk/drawdown.py`)

A ladder, not a cliff:

| Drawdown | Size multiplier |
|---|---|
| < 4% | 1.00 |
| ≥ 4% | 0.75 |
| ≥ 7% | 0.50 |
| ≥ 10% | **0.00 — halted** |

A hard stop at 10% with nothing before it means the system trades at full size
all the way down to the stop. That is the worst possible sizing profile: largest
positions taken while performance is deteriorating.

A separate **daily loss limit** (3% of start-of-day equity) halts the session
regardless of drawdown from peak. It catches the case the ladder misses — a
sharp loss from a fresh equity high, where drawdown-from-peak is still small.

### Exposure and concentration (`risk/exposure.py`)

Exposure is measured as **the sum of `max_loss` across open positions** — not
notional, not premium. For defined-risk structures that is what the account
actually stands to lose. Notional would wildly overstate a spread; premium paid
would understate a credit structure.

| Limit | Default | Catches |
|---|---|---|
| portfolio exposure | 20% | twenty 1% trades that all lose together |
| open positions | 8 | |
| per symbol | 1 | two structures on one underlying are one bet |
| per strategy | 3 | five straddles is a bet on volatility, not five bets |
| per event | 2 | three positions into one Fed meeting is one position |
| per sector | 3 | the classic hidden correlation |
| correlated cluster | 12% | aggregate across the above |

---

## Position sizing

```
contracts = (equity × max_risk_per_trade) / max_loss_per_contract
```

That single line is what makes `max_risk_per_trade` mean what it says.

Sizing by buying power instead — the common alternative — makes position size a
function of how cheap the options happen to be, which is exactly backwards: the
cheapest options are cheap because they are least likely to pay off.

Then every other limit **caps** it, and the smallest cap wins: notional cap,
absolute cap, exposure headroom, open-interest cap, drawdown multiplier.

**Rounding is always down.** A position that rounds up past a limit violates the
limit.

If the result is below `min_contracts`, the trade is rejected — "too large for
the risk budget" is a real answer, and the audit log names the binding
constraint.

`kelly_fraction` is available and capped hard at 0.25. Full Kelly on an edge
estimate this uncertain would be reckless: the estimate's own error dominates the
sizing.

---

## Reading a decision

```bash
imperalx risk check                    # every limit in force
imperalx strategy evaluate --symbol SPY --why
```

```
RISK GATE: REJECTED
  - widest leg spread 13.3% exceeds the maximum 10.0%
  - correlated exposure would reach 14.2%, above the maximum 12.0%
```

A `RiskDecision` carries every check it ran, including the ones that passed. That
is what lets the audit log answer "why did this trade get *through*?" and not
only "why was it blocked?".

---

## Changing a limit

Edit `configs/risk.yaml`, or set the environment variable. No code change.

```yaml
risk:
  max_risk_per_trade: 0.005      # halve per-trade risk
  max_portfolio_exposure: 0.15
```

```bash
MAX_DRAWDOWN=0.07 imperalx paper run
```

**If a limit is wrong, change the limit and say so in the PR.** That is visible,
reviewable and reversible. Weakening the gate to make a result look better is
treated as a conduct issue in `CODE_OF_CONDUCT.md`, not just an engineering
mistake — because the person reviewing the PR six months from now will see the
number and not the reasoning.

---

## What this does not protect against

Stated plainly, because a risk system that oversells itself is worse than none:

- **Early assignment.** American-style short legs can be assigned before
  expiration. Not modelled anywhere.
- **Gap risk beyond max loss.** Defined risk is defined *at expiration*. A
  halt, an early-exercise cascade, or a market that gaps through both wings
  intraday can produce a worse outcome than the payoff curve suggests.
- **Correlation the concentration limits do not see.** Sector labels are coarse.
  Two "technology" names in the same supply chain are more correlated than the
  limit assumes.
- **Liquidity that disappears.** The gate measures liquidity at decision time.
  The spread you can exit at in a stressed market is not the spread you entered
  against.
- **Model error in the edge estimate.** `expected_edge` assumes a lognormal
  terminal distribution. That is wrong in the left tail and especially wrong
  across a binary event. It is weighted 0.30, not 1.0, and the gate checks it
  independently — but it is still a model.
- **Being wrong.** Every limit here bounds the size of a mistake. None of them
  prevents one.
