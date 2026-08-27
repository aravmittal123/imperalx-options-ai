# Research notebooks

Notebooks are for exploration. **Findings do not live here** — a notebook is not
reviewable, not testable, and not reproducible six months later. When a notebook
produces something worth keeping, it moves into `src/` with tests, or into
`docs/strategy_research.md` as prose.

Per spec §19, every notebook must state, near the top:

```
Data period:
Data source:                (synthetic / recorded / which vendor)
Features available at decision time:
Entry assumptions:
Exit assumptions:
Cost assumptions:
Hyperparameters:
Results:
Limitations:
```

That last line is the one that matters. A notebook without it is a
demonstration, not research.

## Suggested notebooks

| Notebook | Question |
|---|---|
| `01_data_exploration.ipynb` | What does the data actually look like? Where are the gaps? |
| `02_volatility_research.ipynb` | How do the four RV estimators disagree, and when? Is the IV/RV ratio predictive? |
| `03_strategy_comparison.ipynb` | Straddle vs strangle: which wins under which regime, and with what sample size? |
| `04_backtest_analysis.ipynb` | Score calibration — does a higher score actually predict a better outcome? |

## Getting started

```python
import sys

sys.path.insert(0, "../src")

from imperalx.config import load_config
from imperalx.data.base import build_provider
from imperalx.pipeline import ResearchPipeline

config = load_config("backtest")
provider = build_provider(config)
pipeline = ResearchPipeline(config, provider)

# Everything below runs offline, with no credentials.
```

```bash
pip install -e ".[research]"
jupyter lab
```

## A caution

The bundled data is synthetic (see `docs/backtesting.md`). A notebook that
explores it is exploring a model, not a market. That is genuinely useful for
understanding how the *system* behaves — and it is not a finding about options.
