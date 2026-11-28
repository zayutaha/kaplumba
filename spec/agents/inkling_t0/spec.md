# T0 — Inkling benchmark harness

The parent scope is `spec/inkling-performance/`. Build a reproducible, non-product harness for the exact Inkling target and drafter in `~/Downloads`. It must capture sampled decode rate, prefill throughput and TTFT, and the full process-tree physical footprint for all required prompts and seeds.

## Restrictions

- Do not load or start any model. The coordinator will run model benchmarks after reviewing the harness and confirming the single-model slot.
- Do not change engine, server, or web UI code. Own only `spec/inkling-performance/bench/` and this agent's handover notes.
- Keep the target/drafter files in Downloads. Do not copy model data into the repository.
- Do not use Python. Harness tools may use shell, Ruby, or Rust.
- Do not stage, commit, or modify files outside the assigned paths.

## Requirements

1. Verify target and drafter path, size, and SHA-256 without loading either model.
2. Capture temperature 0.7, top-p 0.95, top-k 20, 256 generated tokens, for prose, code, and an 8K multi-turn follow-up at seeds 1234, 31415, 27182.
3. Capture fresh-prefix prefill rates at exactly 1,024, 2,048, 8,192, and 16,384 tokens, three repeats each. Separate model load time and TTFT from measured prefill time.
4. Measure full-process-tree physical footprint using `/usr/bin/time -l`; do not use `ru_maxrss` as the footprint.
5. Provide a dry-run or fixture-backed check that verifies command construction and result parsing without a model.

## Acceptance

The harness has clear invocation instructions, emits one machine-readable row per measurement, rejects a prompt with the wrong token count, and the dry-run/fixture check passes. No model process was started.
