# LLMDash

Local-only telemetry dashboard suite for local LLM inference servers. One purpose-built page per backend, sharing the visual language of [BasaltGraph](https://github.com/PhantomLimbSoftware/BasaltGraph) (a separate project — Basalt's own dashboard is not modified by this suite).

![LLMDash launcher](screenshots/launcher.png)

## Pages

| Page | URL | What it shows |
|---|---|---|
| Launcher | `http://127.0.0.1:8455/` | Status dot + one-line summary for every backend: BasaltGraph (:8452), llama.cpp, Ollama |
| Ollama | `http://127.0.0.1:8455/ollama` | Loaded models with VRAM footprint + keep-alive state, installed model list, recent requests with per-request generation/prompt tok/s, running totals, GPU cards |
| llama.cpp | `http://127.0.0.1:8455/llamacpp` | Slot grid (state, context fill, queue position), generation tok/s sparkline, KV-cache usage bar, request queue depth, high-water mark, GPU cards. The monitored server URL is editable in the header (loopback addresses only) and persists in `localStorage` |

![Ollama dashboard](screenshots/ollama.png)

![llama.cpp dashboard](screenshots/llamacpp.png)

## Architecture

`dash_server.py` — one stdlib-only Python HTTP server bound to `127.0.0.1:8455`. No dependencies beyond the Python standard library.

Routes:

- `/`, `/ollama`, `/llamacpp` — the three pages (self-contained HTML, no build step)
- `/status` — health probe for all backends (Basalt `/props`, llama.cpp `/props`, Ollama `/api/version`), used by the launcher dots
- `/gpu` — `nvidia-smi` JSON snapshot (temperature, power draw, VRAM, fan), cached 2 s
- `/ollama-proxy/{ps,tags,version,show}` — passthrough to Ollama's `/api/...` endpoints
- `/ollama-proxy/{chat,generate}` — streaming passthrough to Ollama that also **harvests telemetry**: Ollama reports `eval_count`/`eval_duration`/`prompt_eval_count`/`prompt_eval_duration` per streamed response; the server accumulates per-request and running totals into a ring buffer exposed at `/ollama-proxy/stats`
- `/llamacpp-proxy/{props,slots,metrics}` — passthrough to a llama-server; the upstream is selected with `?base=` and **validated to be a loopback address** (anything else gets HTTP 400 — the relay never becomes an open proxy). `metrics` parses llama.cpp's Prometheus text format into JSON; unknown or missing series simply do not render

## Telemetry caveats (honest limits)

- **Ollama exposes no metrics endpoint.** Generation tok/s is only visible for requests routed *through* this suite's proxy — applications talking directly to Ollama on :11434 are invisible to the dashboard (the page states this on-screen). `/api/ps` provides VRAM and keep-alive; some builds report a far-future `expires_at` sentinel meaning "keep alive indefinitely", which the UI renders as such instead of an absurd countdown.
- **llama.cpp requires `--metrics`** at server start for the Prometheus endpoint to exist (otherwise the metrics series stay empty; `/slots` and `/props` work without it). Metric names follow llama.cpp conventions (`llamacpp:tokens_predicted_seconds`, `llamacpp:kv_cache_usage_ratio`, ...); the parser is defensive and skips anything it does not recognise.
- Everything binds to `127.0.0.1` — nothing is exposed beyond the local machine.

## Run it

```bash
python3 dash_server.py
# open http://localhost:8455/
```

For the llama.cpp page, start a server with metrics enabled, e.g.:

```bash
llama-server -m /path/to/model.gguf --port 8080 --metrics
```

then point the page's header URL field at `http://127.0.0.1:8080` (it persists across reloads).

## Layout

```
dash_server.py   the whole backend: page server + proxies + telemetry harvesting (port 8455)
launcher.html    status overview page
ollama.html      Ollama telemetry panel
llamacpp.html    llama.cpp telemetry panel
screenshots/     launcher + per-panel captures
```

## Relationship to BasaltGraph

This suite is the companion for **Ollama and llama.cpp**. Basalt servers are covered by [BasaltGraph](https://github.com/PhantomLimbSoftware/BasaltGraph) (port 8452). The two projects share no code and neither modifies the other; the launcher simply links to BasaltGraph when it is running.