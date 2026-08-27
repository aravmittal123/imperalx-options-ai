## What changed?

<!-- One paragraph. -->

## Why?

<!-- What problem does this solve? -->

## How tested?

<!-- Which tests, and what did you run manually? -->

## Any strategy assumptions?

<!-- What does this assume about markets, data or execution? -->

## Any risk implications?

<!-- Does this touch the risk engine, sizing, limits, or the execution gate? -->

---

## For strategy changes only

- **Backtest period:**
- **Dataset:** <!-- synthetic / recorded / which vendor -->
- **Performance before:**
- **Performance after:**
- **In-sample vs out-of-sample:**
- **Sample size:**
- **Potential overfitting concerns:** <!-- Name at least one. -->

---

## Checklist

- [ ] `make check` passes (lint, types, tests)
- [ ] New thresholds are in `configs/`, not in code
- [ ] New failure modes raise a structured error from `imperalx.errors`
- [ ] No safety control was weakened to improve a result
- [ ] Result claims state their sample size and data source
