# Direct Inkling llama.cpp benchmark

The coordinator starts and owns the already-loaded local llama.cpp server and supplies its base URL. This client never starts a process or loads a model. Run the server separately and measure its physical footprint with `/usr/bin/time -l` around the server launch; this is a separate OS measurement from the per-request JSONL timings.

The local checkout at `~/.kaplumba/dev/llama.cpp-inkling/tools/server/README.md` documents `POST /apply-template` (messages in, rendered `prompt` out), `POST /tokenize` (`content`, `add_special`, `parse_special`; response `tokens`), `POST /completion` (`prompt`, sampling fields, `n_predict`, `cache_prompt`; response `timings`), and optional `GET /metrics` (Prometheus text, only if server launched with `--metrics`). `server/server.cpp` registers these exact routes; `server-context.cpp` implements template/tokenization. `/completion` with `n_predict: 0` evaluates the prompt without generating; `cache_prompt: false` prevents a reused prefix.

Live mode runs nine sampled decode requests (three categories × three seeds) plus twelve fresh-prefix prefill requests (four exact server-tokenized prompt lengths × three repeats). Prefill prompt construction repeatedly renders with `/apply-template` and checks `/tokenize`; an unrepresentable exact count fails before the measurement. The 8K follow-up is a multi-turn templated conversation and is also required to tokenize to exactly 8,192 tokens. Prompt-only measurements use `n_predict: 0`, `cache_prompt: false`. Decode requests use temperature 0.7, top-p 0.95, top-k 20, 256 tokens, and the requested seed. Each measured case is written as one JSONL row with the request parameters, counts, server timings, client wall time, returned text/token IDs, and target/drafter path, size, and SHA-256. Requests are non-streaming, so this harness does not claim TTFT; a separate streaming client must time the first content event if TTFT is needed. Do not treat aggregate `/metrics` as per-request timing.

```sh
ruby spec/inkling-performance/bench/bench.rb --fixtures
ruby spec/inkling-performance/bench/bench.rb --dry-run
ruby spec/inkling-performance/bench/bench.rb --live http://127.0.0.1:8080 --target ~/Downloads/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --drafter ~/Downloads/dspark-Inkling-2-Mini-Q8_0.gguf
```

Live mode requires the coordinator's already-running model server. It writes `inkling-results.jsonl` by default; choose another path with `--output FILE`.

Fixture and dry-run modes are offline. Live mode is intentionally an explicit opt-in and requires both pinned model files so their expanded path, byte size, and SHA-256 are reported. Do not run it without coordinator approval and an already-loaded server.
