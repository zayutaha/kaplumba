# Representative Inkling route capture

Date: 2026-11-30. One idle, user-approved engine stop/restart; gateway configuration unchanged. Candidate ran as the only model process on local port 9322, then the original installed binary was restored and verified ready on port 9321.

- Model: installed Inkling 2 Mini checkpoint, target hash `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`.
- Candidate route build: `src-48e5c975ad2bb53cf0d6442a4382cf4ac94b1ce43488543b0bf84bae5f7283b1`; binary SHA-256 `7848f098deea3fb151bee8702e5dad542da64241bd8ca06647729bce1618bbdd`.
- Trace switch: `SPLASH_TRACE_EXPERT_ROUTE=1`.
- `routes.log`: 10,258 records, store 1, sequences 1–10,258, including warmup. The full replay validates event continuity and route/missing-ID constraints.
- `prefill.jsonl`: one cold sample for each target 1K/8K/16K. Actual token counts 1,019/8,189/16,379; rates 526.4/611.1/584.6 tokens/s.
- `decode.jsonl`: one 8K seeded prime/follow-up pair, each generated 256 tokens. Prime 52.9 tokens/s; cached follow-up 52.5 tokens/s with 7,872 cached input tokens.
- `replay.json`: request-range LRU proxies at 2.5 GB and 3.3 GB prepared-expert budgets. These are not storage timing or prefetch results.
- `native-status.jsonl`: 84 approximately one-second native-engine status samples during warmup and requests. It does not include synchronized API/gateway footprints, per-sample KV allocation, or attributed file-cache pages. It cannot prove the whole-stack non-KV cap.
- `full-trace-validation.json`: full event continuity/replay output at a diagnostic 20 GB budget.

Benchmark commands were derived from `spec/inkling-performance-100tps/bench/prefill_baseline.mjs` and `decode_baseline.mjs`, changed only to use the local diagnostic port and the server's `count_tokens` endpoint; target repeats were reduced to one for this representative capture. The accepted full battery remains outstanding.
