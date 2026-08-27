# Alpaca setup

## 1. Create a paper account

1. Sign up at <https://alpaca.markets>.
2. Switch to **Paper Trading** in the dashboard.
3. Generate API keys from the paper dashboard. **Paper keys and live keys are
   different** — generating them while the dashboard is in Live mode gives you
   live keys, and ImperalX will refuse to use them.

## 2. Enable options

Options trading requires approval, and the level matters:

| Level | What you can trade | Works with ImperalX? |
|---|---|---|
| 1 | covered calls, cash-secured puts | no strategy here qualifies |
| 2 | long calls and puts | straddles and strangles only |
| **3** | **spreads** | **all five strategies** |

`imperalx alpaca verify` reports your level and says explicitly which strategies
will be rejected below level 3. Verticals and condors submit as `mleg` orders and
need level 3.

## 3. Configure

```bash
cp .env.example .env
```

```env
ALPACA_API_KEY=PK...
ALPACA_SECRET_KEY=...
ALPACA_PAPER=true
ALPACA_BASE_URL=https://paper-api.alpaca.markets
EXECUTION_MODE=paper
EXECUTION_PROVIDER=alpaca_api
```

`.env` is in `.gitignore`. Do not commit it. If a key ever reaches a commit,
**rotate it in the Alpaca dashboard first** — a key in a public repository is
compromised the moment it is pushed, whatever you do to the git history
afterwards.

```bash
pip install -e ".[alpaca]"
```

## 4. Verify

```bash
python scripts/verify_alpaca.py --env paper
# or
imperalx alpaca verify --env paper
```

Read-only. Places no orders. Checks:

```
[PASS] API credentials present    ALPACA_API_KEY and ALPACA_SECRET_KEY are set
[PASS] Configuration              env 'paper' loaded
[PASS] Paper mode                 ALPACA_PAPER=True, base URL https://paper-api.alpaca.markets
[PASS] Account reachable          account …1234, equity $100,000.00
[PASS] Options capability         level 3 — multi-leg (mleg) orders supported
[PASS] Market data                8 bars for SPY, latest close 583.21
[PASS] Option chain               412 contracts, 397 with a two-sided quote, 6 expirations
[PASS] Positions                  0 open position(s)
[PASS] Order endpoint             reachable; 0 open order(s). No order was placed.
```

## 5. Submit a test order

```bash
python scripts/test_paper_order.py --symbol SPY --provider alpaca_api
```

It confirms paper mode, runs the full pipeline, shows the exact order, and
requires you to type `SUBMIT PAPER ORDER` — no `--yes` flag, because a flag is
exactly what gets left in a shell history and re-run by accident.

If the pipeline returns `NO_TRADE` or the risk engine vetoes, the script says so
and exits cleanly. There is nothing to submit, and that is a valid outcome.

To exercise the same path with no network at all, drop `--provider` (it defaults
to the internal simulator).

---

## Common problems

| Symptom | Cause | Fix |
|---|---|---|
| `ALPACA_PAPER must be true` | `.env` has `false`, or the variable is unset in the shell | set it to `true` |
| `base URL host is not a known paper endpoint` | live URL configured | use `https://paper-api.alpaca.markets` |
| `alpaca auth failed` | live keys against the paper endpoint | regenerate keys with the dashboard in **Paper** mode |
| `options_trading_level` is 0 or missing | options not enabled | apply in the Alpaca dashboard |
| `alpaca listed no option contracts in window` | DTE window or strike band too narrow, or the symbol has no listed options | widen `options.expirations` / `options.strikes` in config |
| `alpaca rate limit` | too many requests | the provider raises `ProviderRateLimitError`; reduce universe size or increase `data.cache_ttl_seconds` |
| Market data returns nothing | paper accounts default to the IEX feed, which is thinner than SIP | expected; SIP requires a subscription |

---

## Data feed note

Paper accounts default to **IEX**, which covers a fraction of consolidated
volume. Bars and quotes will differ from what you see on a SIP-backed chart, and
some contracts will show no quote at all.

That is not a bug, and the system handles it correctly: contracts without a
two-sided quote are excluded from candidate generation, and the liquidity gate
rejects what remains if it is too thin. But it does mean paper results on IEX are
not directly comparable to what live SIP data would produce.

---

## What ImperalX will and will not do to your account

**Will:**
- read account, positions and orders;
- read bars, quotes and option chains;
- submit multi-leg options orders to the **paper** endpoint, when you pass
  `--execute` and the risk engine approved.

**Will not:**
- contact a live endpoint — there is no code path;
- submit anything without an explicit `--execute` or a typed confirmation;
- submit anything the risk engine rejected;
- submit a size larger than the risk engine authorised;
- re-submit on a timeout without hitting the broker's duplicate-id protection
  (client order ids are deterministic).
