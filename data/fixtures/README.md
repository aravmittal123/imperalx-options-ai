# Fixtures

Drop real recorded data here to use it instead of the synthetic generator.

## Bar fixtures

`<SYMBOL>_bars.csv`:

```csv
timestamp,open,high,low,close,volume
2024-01-02T16:00:00+00:00,472.16,473.67,470.49,472.65,79000000
```

The provider will use these for the underlying — and will then **refuse** to
serve option chains for that symbol, rather than mixing real bars with simulated
options. A backtest built on that mixture would be neither one thing nor the
other, and its results would be uninterpretable.

To backtest options on real data you need recorded chains; see
`docs/backtesting.md`.

## Earnings calendar

`earnings.csv`:

```csv
symbol,date,session,confirmed
AAPL,2025-01-30,amc,true
MSFT,2025-01-29,amc,true
```

`session` is `bmo` (before market open), `amc` (after market close) or `unknown`.

**Use dates as they were known at the time.** An as-of-today calendar leaks the
future: an earnings date that was later moved, recorded at its final date, tells
a backtest something the system could not have known.

## Macro calendar

`macro_calendar.csv`:

```csv
date,type,description
2025-01-29,fomc,FOMC rate decision
2025-02-12,cpi,January CPI
2025-02-07,nfp,January employment report
```

`type` is one of `fomc`/`fed`, `cpi`, `nfp`/`jobs`, or anything else (treated as
generic macro).

The macro detector reports **no events beyond the file's coverage**, rather than
extrapolating a schedule. That is deliberate: a system that assumes a Fed meeting
happened because one usually does at that time of year is inventing data.
