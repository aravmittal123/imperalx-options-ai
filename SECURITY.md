# Security

## Reporting a vulnerability

Open a private security advisory on the repository, or contact a maintainer
directly. Please do not open a public issue for anything that could expose
credentials or account access.

## What must never be committed

```
.env
.env.*          (except .env.example)
secrets/
credentials/
*.pem
*.key
.alpaca/
mcp.json
```

All of these are in `.gitignore`. `.env.example` is the only environment file in
version control, and it contains no values.

## Where credentials live

Environment variables only, loaded into `imperalx.config.Secrets`. They are
never written into `AppConfig`, never serialised into a report, and never
reach the audit log.

Redaction is applied at two layers, both tested:

* `imperalx.logging.redact` masks any key whose name contains `api_key`,
  `secret_key`, `secret`, `token`, `password` or `authorization`, recursively,
  before anything is logged or written to the audit file.
* `Secrets.masked()` is the only sanctioned way to display credential state; it
  shows `PKAB…MNOP`, never the value.

## Paper-trading enforcement

This project has no live-trading code path.

* `execution.mode` accepts only `paper` and `backtest`. `live` fails schema
  validation.
* `enforce_paper_mode` runs at every CLI entry point and in every execution
  provider's constructor. It verifies the mode, that `ALPACA_PAPER` is true, and
  that `ALPACA_BASE_URL` is a known paper endpoint.
* Alpaca's `TradingClient` is constructed with `paper=True` hard-coded, not read
  from configuration.
* The environment variable named as an "override" exists **only to raise an
  error**. Setting it does not enable anything; there is nothing to enable.

If you fork this project and add a live path, you have taken on a materially
different set of risks than this codebase was designed and tested for. Read
`docs/risk_management.md` first.

## Order-submission safety

* `ExecutionProvider.submit_order` is a template method that calls
  `assert_approved` before delegating to a provider's `_submit`. A subclass
  cannot bypass it, and a test asserts that.
* A `RiskDecision` that is not approved carries `max_position_size == 0`,
  enforced in `__post_init__`. A caller that ignores `approved` and reads the
  size still cannot place a trade.
* A missing risk decision is treated exactly like a rejection. There is no
  "no risk check was run" path to execution.
* Client order ids are deterministic, derived from the candidate and its size,
  so a retry after a network timeout is idempotent at the broker rather than
  opening a second position.

## Secret scanning

Enable GitHub secret scanning and push protection on the repository. Before your
first push:

```bash
git ls-files | grep -E '\.env$|secrets/|credentials/'   # must return nothing
git log --all -p | grep -iE 'PK[A-Z0-9]{16,}|sk-[A-Za-z0-9]{20,}'
```

If a key ever reaches a commit, **rotate it in the Alpaca dashboard first**, then
worry about rewriting history. A key in a public repository is compromised the
moment it is pushed, whatever you do to the git history afterwards.

## Dependencies

Optional integrations (`alpaca-py`, `openai`, `langgraph`, `mcp`, `streamlit`)
are lazily imported and not required by the core. Running the quant engines, the
backtester, the risk engine and the full test suite requires none of them, which
keeps the attack surface of a default install small.
