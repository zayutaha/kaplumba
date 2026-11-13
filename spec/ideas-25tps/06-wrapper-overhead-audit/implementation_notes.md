# implementation notes — 06 wrapper-overhead-audit

## Setup (2026-11-13)
- Production command taken from ~/.kaplumba/bin/splash-chat (start_server): lockf -k -t 0 /private/tmp/claude-501/kaplumba-disk.lock, python -m server.server with ENGINE_ENV, --port 18821, --ple-memory 25165824, --expert-memory 9200M, --max-context 8192, --kv-format int8, --state-format fp32, --verify-rows auto. Engine binary ~/.kaplumba/bin/stack/splash; server package ~/.kaplumba/dev/wt-stack/server (branch agent/stack), not ~/.kaplumba/splash-runtime (which holds only the venv, harness and server-src-9513de3).
- Server started by evidence/serve.py, which loads splash-chat read-only via SourceFileLoader and calls its start_server(18821, 8192). Ready in 34 s. Stopped with SIGTERM to its process group after the runs; no other model process was started or killed.
- Log: ~/.kaplumba/bin/splash-chat-server.log (overwritten by the launch, as splash-chat does). The engine's own per-request "Done ... tok/s" line is the "engine" timer.

## Measurements (300 output tokens, same prompt, nothink preset, one warm server)
| run | engine (log, tok/s) | HTTP client (tok/s) | splash-chat (tok/s) |
|-----|------|------|------|
| A1/B1/A2/B2/A3/B3 | 16.2 / 15.8 / 15.1 / 16.3 / 15.8 / 15.9 | 16.21 / - / 15.14 / - / 15.75 / - | - / 15.8 / - / 16.3 / - / 15.9 |
- Medians: engine 15.85 tok/s (63.1 ms/token); HTTP client 15.75 (63.5 ms/token); splash-chat 15.9 (62.9 ms/token).
- Ranges: engine 15.1-16.3; HTTP 15.1-16.2; chat 15.8-16.3. Ranges overlap fully.
- TTFT: engine 3.9-4.2 s, client 3.9-4.2 s, chat 3.9-4.0 s. Identical, so no pre-first-token overhead.
- HTTP client median inter-chunk gap 76-84 ms; chunks arrive in bursts (1.8-1.9 tokens per speculation cycle), so per-event gaps are not per-token cost.

## Attribution (ms/token, against engine timer 63.1)
- HTTP/SSE/JSON/localhost TCP/client loop: +0.4 (63.5 - 63.1). Upper bound; within run-to-run spread.
- splash-chat terminal printing and its own counting: -0.2 (62.9 - 63.1), i.e. zero within noise.
- Detokenize, sampling and token emission live inside the engine timer, so they are not split out here. They cannot be separated from the engine's own number without engine instrumentation (out of scope: no engine kernel changes).
- Total wrapper gap: ~0.4 ms/token, not ~10 ms/token.

## Divergence from spec premise
- The 17.7 tok/s chat figure comes from spec/splash-chat-ab/evidence/ab.md (an older A/B), not from today's run. Today's chat reads 15.9 median, and the engine's own timer reads 15.85 on the same box and binary. The box/state drifted; the chat-vs-engine gap is absent.
- The 21.8 "step model" figure is an estimate, not a measured raw rate, so the 0.81 factor it implies is not a measured wrapper cost.
- Counting method: both splash-chat and the engine use decode tokens over first-token-to-done time. They agree within 0.1 tok/s, so the counting method is not an artifact here.

## Decision
- Acceptance: gap explained within 2 ms/token (met: 0.4 ms/token). The threshold of +1.5 tg/s in splash-chat cannot be met by wrapper changes because there is no wrapper cost above noise. Written proof that the gap is not present (engine and chat agree) stands in its place.
- T3 skipped: no fix branch, no flag. The smallest honest "fix" would be nothing.
- Caveat: n=3 per path on one warm server. The spread is 1 tok/s, so 0.4 ms/token is the resolution limit, not a precise figure.

## Commands
- Server: ~/.kaplumba/splash-runtime/.venv/bin/python -I /tmp/wrap06/serve.py (copy in evidence/serve.py)
- Client: ~/.kaplumba/splash-runtime/.venv/bin/python -I evidence/bench_http.py
- splash-chat path: printf '<prompt>\n/exit\n' | ~/.kaplumba/bin/splash-chat --port 18821 --max-tokens 300
