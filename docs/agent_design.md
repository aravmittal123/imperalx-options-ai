# Agent design

## The claim, and how it is tested

The agent layer is orchestration. Deleting it would change no quantitative
behaviour.

That is not a stylistic preference — it is asserted directly in
`tests/unit/test_agents.py::TestGraphMatchesPipeline`, which runs the same inputs
through `TradingGraph` and `ResearchPipeline` and requires the same decision.

Spec §22 puts it plainly: *do not create agents just for presentation.* Each
agent below owns one stage and adds exactly one thing — orchestration, and where
it helps, narration.

---

## The eight agents

| Agent | Owns | Writes | Adds |
|---|---|---|---|
| `EventAgent` | event detection | `event_scan` | optional interpretation |
| *(market state node)* | assembling `MarketState` | `market_state` | point-in-time assembly |
| `RegimeAgent` | regime classification | `regime` | audit record |
| `VolatilityAgent` | volatility analysis | `volatility` | records what was *not* measurable |
| `OptionsAgent` | expiration + strike selection | `chain_view` | records why |
| `StrategyAgent` | candidates, scoring, selection | `candidates`, `breakdowns`, `selection` | orchestrates plugins; catches a broken one |
| `RiskAgent` | the veto | `risk_decision`, `approved` | nothing — deliberately |
| `ExecutionAgent` | order building and submission | `execution_result` | dry-run default |
| `PerformanceAgent` | recording the decision | `performance` | pairs prediction with outcome |

`RiskAgent` is the thinnest on purpose. It calls `RiskEngine`, records the
verdict, and stops. It consults no model — `Agent.__init__` is called with
`llm=None` explicitly — and has no path by which a rejection can be softened,
retried or overridden.

---

## State

`TradingState` is a `TypedDict`, so a node writing a key no other node expects is
a type error rather than a runtime surprise.

**Single-writer.** Each agent declares `writes`, and `TradingGraph.__init__`
raises if two agents claim the same key. Shared mutable state with several
writers is how an orchestration layer starts producing decisions nobody can trace
back to a cause.

**Everything is audited.** Not a summary of a decision — the structured record
the deterministic layer produced.

---

## Routing

```
event → market_state ─┬─(no data)──────────────→ END
                      └─→ regime → volatility → options → strategy
strategy ─┬─(NO_TRADE)────────────────────────→ performance
          └─→ risk ─┬─(VETO)──────────────────→ performance
                    └─→ execution ────────────→ performance
```

Three branches short-circuit the run, and **all three are successful outcomes**,
not error paths:

- no usable market state — never trade blind;
- `NO_TRADE` — a complete answer, straight to reporting;
- a veto — ends before execution. There is no retry branch, by design.

Routing decisions are pure functions of the state
(`orchestration/routing.py`), so control flow is as reproducible as the
arithmetic inside it.

---

## LangGraph, and why it is optional

LangGraph is used when installed. When it is not, `SequentialGraph` executes the
same nodes with the same routing.

That fallback is the clearest available statement of where the logic lives. If
swapping the orchestration framework changed a single decision, the logic would
be in the framework — and it is not.

It also means the agent layer is testable in four seconds with no extra
dependency.

---

## The LLM's role

Permitted (spec §24): event interpretation, decision explanation, research
summarisation, tool selection, orchestration.

Forbidden: computing P&L, computing risk, bypassing risk, inventing market data,
inventing Greeks, inventing quotes, deciding position size.

Enforced structurally, not by prompt:

1. **No code path exists** by which a model writes to a `StrategyCandidate`.
   Every numeric field is produced by the payoff engine from real quotes.
2. `assert_no_forbidden_fields` rejects any response mentioning `max_loss`,
   `max_profit`, `break_even`, `greeks`, `quotes`, `position_size` or
   `risk_approved` — recursively, so a nested attempt is caught too.
3. Narration failure is a no-op. A model outage, a malformed response, a rejected
   payload — all three produce `None` and the run continues unchanged.
4. `LLM_DISABLED=true` runs the entire system with a deterministic stub.

A prompt asking a model to behave is a request. A design in which misbehaviour
has no effect is a guarantee.

Prompts live in `src/imperalx/llm/prompts/` as versioned Markdown, and a test
asserts every one of them states the numeric prohibition — so a reader of the
prompts is not misled about what the code enforces.

---

## Adding an agent

1. Subclass `Agent` in `src/imperalx/agents/`, set `name` and `writes`.
2. Implement `run(state) -> dict`, returning **only** the keys you declared.
3. Register it in `TradingGraph.agents` and add a node in `_node_specs`.
4. Add routing in `_build_sequential` and `_build_langgraph` if it branches.
5. Test that it writes only its declared keys, and that the graph still matches
   the pipeline.

**Before you add one, ask what it does that the pipeline does not.** If the
answer is "it wraps a function call", the honest version is a function call. The
eight agents here exist because each corresponds to a real stage with a real
input, a real output and a real failure mode — not because eight is a good
number of agents to have.
