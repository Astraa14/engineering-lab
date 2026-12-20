# Engineering Lab

Daily test-backed mini-builds and engineering exercises by **Cee Jay Niño** ([`Astraa14`](https://github.com/Astraa14)) across four core tracks:

- **`appsec/`** — Application security validators, defensive parsers, and OWASP verification helpers
- **`networking/`** — Subnetting, CIDR/IPv6 math, protocol framing, and Cisco/NetAcad utilities
- **`embedded/`** — Microcontroller logic simulations, watchdog state machines, and telemetry parsers
- **`ai_mcp/`** — Tool-calling schemas, prompt/output validators, and minimal MCP protocol utilities

All modules use the **Python standard library** only (zero external runtime dependencies) and ship with thorough `pytest` unit tests enforced by GitHub Actions CI.

## Running Tests

```bash
python -m pytest -v
```

## Log

See [DAILY_LOG.md](DAILY_LOG.md) for the index of merged lab builds.
