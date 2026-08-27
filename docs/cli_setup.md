# Alpaca CLI setup

ImperalX can execute and run diagnostics through the Alpaca command-line tool.
It exists as a third execution path and as a fallback for environments where a
Python SDK is inconvenient.

> **The Alpaca CLI is an active preview interface.** Its command syntax and JSON
> shape can change between versions. All CLI-specific code is isolated in
> `imperalx/execution/alpaca_cli.py`; nothing outside that module knows the CLI
> exists. If the syntax changes, one file changes.

## Install

Follow Alpaca's installation instructions for the `alpaca` binary, then:

```env
EXECUTION_PROVIDER=alpaca_cli
ALPACA_CLI_PATH=alpaca        # or an absolute path
ALPACA_API_KEY=PK...
ALPACA_SECRET_KEY=...
ALPACA_PAPER=true
```

## Verify

```bash
imperalx paper status --env paper
```

The provider's health check reports the detected CLI version, so a syntax break
shows up as a clear diagnostic rather than a mysterious parse failure mid-session.

## How the wrapper behaves

Per spec §28, every invocation has:

- **an explicit timeout** — `ProviderTimeoutError` on expiry, never a hang;
- **exit-code checking** — a non-zero exit raises with `stderr` attached;
- **JSON parsing** — `MalformedResponseError` with the first 400 characters of
  output when parsing fails;
- **stderr capture** — attached to the structured error, not discarded;
- **no shell** — arguments are passed as a list, never interpolated into a
  command string.

The paper endpoint is pinned in the subprocess environment on every call, so a
stale CLI profile cannot redirect it.

## When to use it

- **Diagnostics.** Quick account and position checks without a Python session.
- **Automation.** JSON output pipes cleanly into other tooling.
- **Environments where installing `alpaca-py` is awkward.**

For normal operation, `alpaca_api` is the better default: it is a stable
interface, it polls order status properly, and it does not spawn a subprocess per
call.
