# Current live baseline — 2026-11-30

Captured through the existing Studio gateway with the one already-running Splash engine; no second model process was started and no serving flag or model file was changed.

## Runtime identity

- Model: `local/inkling-2-mini`; target SHA-256 `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`; loaded-layout SHA-256 `7c5b89bd0dc9bdab18863b12be93614562ad72d0a8e0a3c43191eaa4622538a3`.
- Current build ID: `src-d9d5be5f4da524730ec718e4996cea6481852c51960a7c97e78e9e4e867dc514`; BF16, unquantized KV; expert cap 8,589,784,592 bytes.
- Current server args: `--max-memory 17G --max-context 65536 --kv-format bf16 --verify-rows auto --max-cache-disk 4G --expert-memory 8G --max-concurrent-requests 2`.
- This differs from saved T2: its build ID was `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, context 17,408, disk cache 0, concurrency 1. The old T2 data is not a matched baseline for the current service.

## Speed

Three 256-token samples per decode case; temperature 1, top-p 1, top-k 50, thinking on/high. Rates are tok/s.

| Decode case | Samples | Median |
|---|---:|---:|
| Prose | 61.7, 54.9, 64.7 | 61.7 |
| Code | 59.6, 62.1, 55.9 | 59.6 |
| 8K follow-up | 54.6, 56.9, 52.8 | 54.6 |

Cold prefill, three samples each; each prompt used a new cache salt and no cached prompt tokens.

| Prompt target | Actual prompt tokens | tok/s samples | Median |
|---:|---:|---:|---:|
| 1K | 1,019 | 588.7, 593.6, 604.3 | 593.6 |
| 2K | 2,054 | 621.8, 622.9, 622.6 | 622.6 |
| 8K | 8,189 | 609.8, 618.7, 619.5 | 618.7 |
| 16K | 16,379 | 596.2, 594.0, 589.3 | 594.0 |

Neither speed target is met by this baseline.

## Memory

`bench/stack_memory_monitor.mjs` sampled `/usr/bin/footprint` for the API, native engine, lock wrapper, and every Studio gateway using that API, plus Splash `/status` once per second. It subtracts only `kv.active_bytes`; allocated/reserved KV is recorded but not subtracted. The JSONL contains 224 samples, and every sample includes native engine PID 44278.

- During active requests, the native engine's own non-KV process footprint reached **15,302,874,128 bytes** (engine `phys_footprint` minus synchronized active KV). This is over the 8,000,000,000-byte limit by 7,302,874,128 bytes, before adding the API or Studio gateway.
- The summed whole-stack `phys_footprint` minus active KV peaked at **16,766,052,384 bytes**. Treat the process sum as a conservative bound because shared pages may be charged more than once; the engine-only measurement already demonstrates the scale of the gap.
- Weights remained loaded during the measured run. Idle weight release was not active during any of the 224 samples.

Raw outputs: `current-live-decode.jsonl`, `current-live-prefill.jsonl`, and `current-live-stack-memory.jsonl`.

## Harness checks and limits

`node --check` and the monitor self-test pass. Deliberately disabling descendant PID discovery made the self-test fail with `PID selection mismatch: 10,13,14`; restoring recursive discovery made it pass. An initial capture missed the engine because it only followed one child level; it was discarded and overwritten by the corrected 224-sample capture. The footprint sum can conservatively double-count shared pages, so this run proves a large measured excess but does not provide a deduplicated physical-page total. No candidate optimization has been tested yet.
