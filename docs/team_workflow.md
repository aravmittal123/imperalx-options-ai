# Team workflow

## Branches

```
main         protected; releases only, never committed to directly
develop      integration branch
feature/*    new work
fix/*        bug fixes
research/*   experiments that may never merge
```

Suggested split for a team of four or five:

```
feature/options-engine       chain analysis, liquidity, fill modelling
feature/risk-engine          limits, sizing, exposure, drawdown
feature/strategy-<name>      one strategy per branch
feature/backtesting          engine, costs, metrics, reports
feature/alpaca-mcp           the MCP execution path
feature/dashboard            Streamlit views
research/volatility-study    an experiment, not a deliverable
```

The module boundaries are the seams: a strategy branch touches
`strategies/my_strategy.py` and `configs/strategies.yaml`, and nothing else. That
is the property the plugin architecture exists to give you, and it is what lets
four people work in parallel without constant conflicts.

---

## Day-to-day

```bash
git checkout develop && git pull
git checkout -b feature/my-thing

# work

make check          # lint + types + tests, all offline
git push -u origin feature/my-thing
# open a PR into develop
```

`make check` is what CI runs. Run it before pushing; it takes about ten seconds.

---

## Review

Every PR uses the template in `.github/pull_request_template.md`. Reviewers
check:

- does `make check` pass?
- are new thresholds in `configs/` rather than in code?
- does every new failure mode raise a structured error?
- for a strategy: are there payoff, max-loss and risk tests?
- for a result claim: is the sample size stated, and does it support the claim?
- **does anything weaken a safety control?**

That last question is the one worth being unpopular about. See
`CODE_OF_CONDUCT.md`.

---

## Working in parallel without collisions

**Config conflicts.** `configs/strategies.yaml` is the file most likely to
conflict, because every strategy branch adds a block to it. Add your block at the
end and resolve by keeping both — the blocks are independent.

**The feature branch that never merges.** `research/*` branches are expected to
be abandoned. Do not treat an abandoned experiment as a failure; treat an
experiment that was never written down as one. Record what you learned in
`docs/strategy_research.md` or in a PR description even when the code does not
merge.

**Two people on the risk engine.** Don't. It is the one module where a merge
conflict resolved carelessly has real consequences. Coordinate.

---

## Hackathon-specific

With a fixed deadline, the ordering that has worked:

1. **Get `imperalx doctor` green for everyone on day one.** A teammate who
   cannot run the tests cannot contribute.
2. **Freeze the risk engine early.** It is the component whose correctness the
   demo depends on and the one nobody should be editing at 2am.
3. **Write the demo script before the last day.** The three commands in the
   README's demo section — approve, decline, smoke test — should be runnable at
   any point, not assembled at the end.
4. **Keep synthetic-data caveats in the report generator, not in the presenter's
   memory.** They are in `backtesting/reports.py` and print automatically. Nobody
   has to remember to say them.
5. **Record the audit log for one full decision.** It is the most convincing
   artefact the system produces, and it takes one command.

---

## Definition of done

For a strategy:

- [ ] hypothesis written in the module docstring
- [ ] implements `Strategy`, registered in config
- [ ] payoff test, max-loss test, defined-risk test
- [ ] backtested and compared against the existing strategies on one window
- [ ] in-sample and out-of-sample reported separately
- [ ] assumptions and limitations documented
- [ ] `make check` green

For anything touching risk or execution:

- [ ] all of the above
- [ ] a test that tries to get a bad trade approved and fails
- [ ] explicit statement in the PR of what safety property changed, if any
