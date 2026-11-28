# Handover notes

- Parent scope: `spec/inkling-performance/`.
- The earlier T0 worker made a dry-run benchmark using a custom adapter API; parent review rejected its live endpoint assumptions because they were not llama.cpp routes. Preserve the fixture/dry-run work where useful, replace the live protocol.
- No model run, server startup, product source change, or commit is authorized for this worker.
- Own only `spec/inkling-performance/bench/` and `spec/agents/inkling_t0d/`.
- Initial checkout discrepancy: `spec/inkling-performance/bench/` did not exist, despite the task describing a previous harness. Created the directory and client from the assigned spec; there were no earlier fixture files to preserve.
- Verified local API in `~/.kaplumba/dev/llama.cpp-inkling/tools/server/README.md` and route registration in `tools/server/server.cpp` (routes around lines 177-208). `server-context.cpp` implements `/apply-template` and `/tokenize` around lines 6392-6455. Documentation specifies `/completion` zero-token prefill (`n_predict: 0`), cache disabling, the response timing object, tokenize's `tokens` array and template's `prompt` string. `GET /metrics` requires server `--metrics` and is Prometheus text.
- Added `bench/bench.rb` with explicit offline `--fixtures` and `--dry-run`, plus opt-in direct API support and model file identity (path/size/SHA-256). Live call requests use only `/apply-template`, `/tokenize`, `/completion`; metrics route is documented for coordinator cross-check but not needed in local smoke path.
- Checks run: `ruby -c spec/inkling-performance/bench/bench.rb`; `ruby .../bench.rb --fixtures`; `ruby .../bench.rb --dry-run`; `git diff --check`. All passed. No network or model/server process started. No commit made per worker request.
- Limitation for coordinator: no real API transaction was performed, as explicitly required. Live client currently demonstrates the prompt-only single sample; it does not itself orchestrate the full decode/prefill matrix. The dry-run prints the planned matrix. Actual endpoint acceptance and measured TTFT remain coordinator work.
- Coordinator accepted this as the direct-route client scaffold only. The live matrix is assigned to the follow-up T0-B2 task. Commit hash will be added after the scaffold commit.
- Direct-route scaffold committed as `34a81100`.
