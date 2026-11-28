# Direct Inkling llama.cpp benchmark

The coordinator starts and owns the already-loaded local llama.cpp server and supplies its base URL. This client never starts a process. Use `/usr/bin/time -l` around the server launch for operating-system physical-footprint measurement; the response's `timings` are server timings and the client stopwatch separately records request wall time/TTFT.

The local checkout at `~/.kaplumba/dev/llama.cpp-inkling/tools/server/README.md` documents `POST /apply-template` (messages in, rendered `prompt` out), `POST /tokenize` (`content`, `add_special`, `parse_special`; response `tokens`), `POST /completion` (`prompt`, sampling fields, `n_predict`, `cache_prompt`; response `timings`), and optional `GET /metrics` (Prometheus text, only if server launched with `--metrics`). `server/server.cpp` registers these exact routes; `server-context.cpp` implements template/tokenization. `/completion` with `n_predict: 0` evaluates the prompt without generating; `cache_prompt: false` prevents a reused prefix.

For each input, render the chat messages through `/apply-template`, tokenize that exact rendered string on the server, and use the resulting count. Prompt-only measurements use `n_predict: 0`, `cache_prompt: false`. Decode requests use temperature 0.7, top-p 0.95, top-k 20, 256 tokens, and the requested seed. `/completion` is non-streaming here, so client wall time is completion latency; for a streamed client TTFT is measured from request start to first content event. Do not treat aggregate `/metrics` as per-request timing.

```sh
ruby spec/inkling-performance/bench/bench.rb --fixtures
ruby spec/inkling-performance/bench/bench.rb --dry-run
ruby spec/inkling-performance/bench/bench.rb --live http://127.0.0.1:8080 --target ~/Downloads/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --drafter ~/Downloads/dspark-Inkling-2-Mini-Q8_0.gguf
```

Fixture and dry-run modes are offline. Live mode is intentionally an explicit opt-in and requires both pinned model files so their expanded path, byte size, and SHA-256 are reported. Do not run it without coordinator approval and an already-loaded server.
