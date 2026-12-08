# Claude Agent SDK Gateway

A stateless, OpenAI Responses-compatible HTTP gateway backed by the official Python Claude Agent SDK. It uses Claude Code’s default credentials, with no proxy or separate credential store. This project is not affiliated with Anthropic or OpenAI.

## Install and run

Requires Python 3.10+ and a working Claude Code login for the user running the gateway. If needed, sign in with Claude Code as that user before starting the service.

From the checkout:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
```

To run in the foreground instead of using systemd:

```sh
.venv/bin/claude-agent-sdk-gateway
```

```sh
curl --fail-with-body http://127.0.0.1:8933/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"claude-opus-5-5","input":"Say hello."}'
```

Use `http://127.0.0.1:8933/v1` as the client base URL. If you set a gateway token, send it as `Authorization: Bearer <token>`; it is not forwarded upstream.

## Deploy with systemd

Check out the repository at `~/claude-agent-sdk-gateway` and install it in `.venv` as above. Save this as `~/.config/systemd/user/claude-agent-sdk-gateway.service` (create the directory if needed). Adjust `ExecStart` if your checkout is elsewhere.

```ini
[Unit]
Description=Claude Agent SDK Gateway

[Service]
ExecStart=%h/claude-agent-sdk-gateway/.venv/bin/claude-agent-sdk-gateway
Restart=on-failure

[Install]
WantedBy=default.target
```

```sh
systemctl --user daemon-reload
systemctl --user enable --now claude-agent-sdk-gateway.service
curl --fail http://127.0.0.1:8933/healthz
journalctl --user -u claude-agent-sdk-gateway.service -f
```

To start at boot and keep running after logout, enable lingering with `loginctl enable-linger "$USER"` (may require administrator authorization). To deploy an update, update the checkout, rerun `.venv/bin/python -m pip install .`, and run `systemctl --user restart claude-agent-sdk-gateway.service`.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `CLAUDE_GATEWAY_HOST` | `127.0.0.1` | Listening interface |
| `CLAUDE_GATEWAY_PORT` | `8933` | Listening port |
| `CLAUDE_GATEWAY_TOKEN` | unset | Client bearer token; required outside loopback |
| `CLAUDE_GATEWAY_MODELS` | `claude-opus-5-5,sonnet,haiku` | Model IDs advertised by `/v1/models` |
| `CLAUDE_GATEWAY_TIMEOUT` | `180` | SDK timeout in seconds |

For systemd overrides, set `Environment=` under `[Service]` in a drop-in. Keep the listener on loopback unless you have a trusted network path or a TLS-terminating reverse proxy; the gateway serves plain HTTP.

## API behavior

- `POST /v1/responses` supports text and client-declared functions, with JSON or SSE (`"stream": true`). A completed SSE response includes the full output in `response.completed`.
- Send the full transcript on every request. For each `function_call`, execute it on the client and include the original call and a `function_call_output` with the same `call_id` in the next transcript. The gateway returns parallel calls without executing them. Edits to history take effect on the next request; no session is reused across requests.
- Unsupported options return HTTP 400 with a field-specific `invalid_request_error`. Examples: `previous_response_id`, `store: true`, non-text content, hosted tools, strict schemas, and tool choice other than `auto` or `none`.
- The pinned SDK is configured to send one `POST /v1/messages` per inference request, without `/api/hello` probes or inference retries. Built-in tools and ambient MCP connectors are disabled. Claude Code credential refresh is separate; startup failures can prevent inference entirely.
- Prompt caching uses a five-minute breakpoint on the previous user turn (or the first user turn for a single-turn request) to reuse unchanged history. Edits can invalidate the cache from the changed block onward.
- `GET /v1/models`, `GET /health`, and `GET /healthz` are local checks and do not verify upstream access.

## Tests

```sh
.venv/bin/python -m unittest -v
```

Tests run the pinned SDK against a local fake upstream. No real credentials or live inference are needed.
