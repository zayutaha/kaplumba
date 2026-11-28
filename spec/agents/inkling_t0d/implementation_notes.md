# Handover notes

- Parent scope: `spec/inkling-performance/`.
- The earlier T0 worker made a dry-run benchmark using a custom adapter API; parent review rejected its live endpoint assumptions because they were not llama.cpp routes. Preserve the fixture/dry-run work where useful, replace the live protocol.
- No model run, server startup, product source change, or commit is authorized for this worker.
- Own only `spec/inkling-performance/bench/` and `spec/agents/inkling_t0d/`.
