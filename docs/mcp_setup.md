# Alpaca MCP setup

ImperalX can execute through the official Alpaca MCP server instead of the REST
API. Both paths are behind `ExecutionProvider` and submit identical orders — the
MCP path exists so that the architecture's claim (API, MCP and CLI are
interchangeable) is demonstrated rather than asserted.

## Install

```bash
pip install mcp
```

Then install the Alpaca MCP server per its own instructions.

## Configure

```env
EXECUTION_PROVIDER=alpaca_mcp
ALPACA_MCP_COMMAND=alpaca-mcp-server
ALPACA_API_KEY=PK...
ALPACA_SECRET_KEY=...
ALPACA_PAPER=true
```

The provider launches the server as a subprocess with the paper endpoint pinned
in its environment, exactly as the CLI provider does. Credentials are passed via
environment variables and never written to a file.

## Toolsets

Requested toolsets are configured in `configs/default.yaml`:

```yaml
# imperalx.execution.alpaca_mcp.DEFAULT_TOOLSETS
account, trading, assets, options-data, stock-data, news
```

**Keep this list as short as the task needs.** The server can expose considerably
more. Granting an agent-facing tool surface wider than the task requires is how
an autonomous system acquires capabilities nobody decided to give it — and the
cost of over-granting is invisible until something uses one.

## Verify

```bash
imperalx alpaca tools --env paper
```

Lists what the server actually exposes, alongside what was requested. A gap
between the two is worth investigating before you rely on it.

## Session model

Each call opens a short-lived stdio session rather than holding one open. That
costs a little latency and buys robustness: a crashed or wedged server affects
one call instead of the whole session, and there is no long-lived subprocess to
leak.

## Security

- Credentials come from the environment, never from a committed file.
- `mcp.json` is in `.gitignore`.
- The paper endpoint is pinned on every invocation, so a stale client profile
  cannot redirect the server.
- `enforce_paper_mode` runs in the provider's constructor, before any tool call.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `the 'mcp' package is not installed` | `pip install mcp` |
| `could not list MCP tools` | the server command is wrong or not on `PATH` |
| `MCP call timed out` | the server did not start; run the command manually to see its output |
| `expected a JSON object from the MCP tool` | the server returned prose where structured output was expected — a version mismatch |
