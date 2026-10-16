# Pure autoregressive decode performance specification

**Status:** Active implementation, authorized by the user on 2026-10-16.
**Target:** Gemma 4 31B `Gxma-repacked`, EXL3 approximately 3.0 bpw with a 6-bit language-model head, on Apple M4 Pro (20 GPU cores, 273 GB/s stated peak unified-memory bandwidth, 24 GiB RAM).

## Goal

Deliver pure single-token autoregressive decode at at least 19.50 tokens/s when the measured token is sampled with exactly 512 KV positions, and at least 18.00 tokens/s with exactly 16,384 KV positions, measured using the existing `decode_tok_s` metric. Because that metric excludes the first sampled token, acceptance uses a two-token run with an N−1 prompt: one forward appends the first generated token and reaches N cached positions before the timed second token is sampled. The primary acceptance run uses temperature 1.0, top-k 64, and top-p 0.95, exercising the existing on-device sampler. Preserve the checkpoint, complete vocabulary projection, exact greedy output, and the existing sampled distribution and RNG behavior. At 16,384 positions, full-attention layers read 16,384 keys and sliding layers read their 1,024-key window. These are required end-to-end targets. The 16k target is within roughly 6.2% of stated wire peak before arithmetic, dispatch, and other work, so each candidate must pass correctness and isolated performance gates before it is considered viable. Continue optimization until both targets are met; an empirical-ceiling report is evidence for choosing the next experiment, not an alternate completion criterion.

## Non-goals and restrictions

- Decode remains single-model, one-token-at-a-time autoregressive decode. Exactly one ordinary model forward produces each next token. No speculative decoding, draft model, MTP, DFlash, Medusa/EAGLE, n-gram lookup, prompt-cache prediction, token reuse, skipped evaluation, or other shortcut/cheat.
- No n-gram lookup, prompt-cache prediction, approximate token reuse, or skipped model evaluation.
- No quality loss. At temperature 0, token IDs must match the baseline exactly. At temperature 1, `top_k=64`, `top_p=0.95`, preserve exact logits/probabilities, candidate ordering and tie behavior, sampler RNG state transitions, and fixed-seed outputs.
- Keep the complete 262,144-token vocabulary projection. Do not prune, approximate, or sparsify the LM head.
- No KV-cache quantization or reduced-precision KV representation.
- No Python in the engine, CLI, or deliverable benchmark tooling. Existing repository policy also forbids adding Python-based project tools.
- Single-user chat only. No multi-user scheduling, request batching, or serving work is in scope.
- Stay within 24 GiB physical memory and require zero swap growth during acceptance runs. Measure macOS physical footprint; `ru_maxrss` is not a substitute.
- Do not claim a performance or test-coverage result unless the exact production path was exercised and its test passed a fail-first sabotage check.

## Physical ledger

All decimal GB values below use 1 GB = 1,000,000,000 bytes. Traffic values are model-derived byte counts for one decode step and are lower-bound accounting, not measured DRAM transactions. They do not include cache-line amplification, allocator metadata, or incidental reads/writes.

| Traffic | Bytes per step | Decimal size |
|---|---:|---:|
| Trellis-heavy packed matrix/head tensors | 12,039,487,488 | 12.039487488 GB |
| Complete streamed decode weights, including auxiliary tensors | 12,058,001,636 | 12.058001636 GB |
| Sliding-window KV at 16,384 keys (50 layers × 1,024 keys) | 838,860,800 | 0.838860800 GB |
| Full-attention KV at 16,384 keys (10 layers × 16,384 keys) | 1,342,177,280 | 1.342177280 GB |
| Total KV at 16,384 keys | 2,181,038,080 | 2.181038080 GB |
| Complete weight + KV traffic at 16,384 keys | 14,239,039,716 | 14.239039716 GB |
| KV at 512 keys (50 sliding + 10 full layers) | 461,373,440 | 0.461373440 GB |
| Complete weight + KV traffic at 512 keys | 12,519,375,076 | 12.519375076 GB |

At 19.50 tok/s, the 512-key step budget is 51.282 ms. Moving the accounted 12.5194 GB in that interval requires 244.13 GB/s average effective bandwidth; at a 245 GB/s stream rate it takes 51.10 ms and leaves about 0.18 ms for all non-traffic work. At 273 GB/s it takes 45.86 ms and leaves 5.42 ms.

At 18.00 tok/s, the 16,384-key step budget is 55.556 ms. Moving the accounted 14.2390 GB requires 256.30 GB/s average effective bandwidth; at 245 GB/s the traffic floor is 58.12 ms, already slower than target. At 250.5 GB/s it is 56.84 ms, at 253.6 GB/s it is 56.15 ms, and at the stated 273 GB/s peak it is 52.16 ms, leaving 3.40 ms for all non-traffic work. Thus the 16k target is not disproven by the wire peak, but requires near-peak aggregate traffic service and very little other work. A copy benchmark or burst peak does not establish that a mixed GEMV+attention decode step can sustain the same rate.

The established baseline is reused from `spec/native-mtp-decode-30pct/evidence/baseline.csv`: sampled decode was 12.990 tok/s at 16,384 prompt tokens; the closest short sampled runs were 14.199–14.39 tok/s, but did not use an exact 512-key measured context. Do not repeat baseline benchmarks. Previously reported 245 GB/s streaming, 250.5 GB/s copy, and 253.6 GB/s burst observations are context only, not acceptance evidence.

## Requirements

- **R1 — Decode policy:** Execute exactly one model forward for each emitted token, with no draft/verification path, n-gram reuse, or prediction shortcut.
- **R2 — Quality identity:** Preserve exact greedy token IDs and, for sampled mode, exact production logits/probabilities, candidate ordering, RNG transition, and fixed-seed token IDs at `temperature=1.0`, `top_k=64`, `top_p=0.95`.
- **R3 — Model scope:** Use the specified checkpoint and project all 262,144 vocabulary entries. Preserve unquantized KV cache representation.
- **R4 — Performance target:** In uninstrumented chat runs, achieve at least 19.50 tok/s (at most 51.28 ms/token) when the measured token is sampled with exactly 512 KV positions and 18.00 tok/s (at most 55.56 ms/token) at exactly 16,384 KV positions. Use `decode_tok_s`; prefill is outside its timed interval. This metric excludes the first sampled token and times subsequent forwards, so a two-token run uses an N−1 prompt and one decode forward that appends the first generated token, reaching N cached positions before the measured token is sampled. Report actual per-layer KV lengths, median step latency, and tok/s for greedy and sampled modes; sampled mode at temperature 1.0, top-k 64, top-p 0.95 is primary acceptance.
- **R5 — GEMV throughput and candidate isolation:** Prioritize the live GEMV path, whose reported retirement rate is about 206 GB/s, and investigate load scheduling and tile-loop unrolling as separate experiments toward about 235 GB/s. These are diagnostic optimization waypoints, not substitutes for R4. First identify the live Gate/Up kernel selected for this checkpoint. `fused2_co` is reported by current path-selection probes as shadowed by the two-column kernel for the default MLP path; do not count a change to it as a live optimization unless T0 demonstrates otherwise. Keep the floating-point accumulation sequence and contraction behavior identical to production; reject any raw output bit mismatch.
- **R6 — Placement diagnosis:** Test whether the observed same-shape Gate/Up throughput spread follows tensor identity, base offset, or run order. Do not change model weight placement unless controlled measurements show a repeatable model-wide gain.
- **R7 — Existing launch fusion audit:** Verify which norm/RoPE/QKV/cache-append path is selected in production. Since fused cache append is already the default path on this checkout, do not count it as a new optimization or remove the fallback absent evidence.
- **R8 — Attention candidate isolation:** Test grouped-query V reuse only if it preserves the 13-split selection, exact per-head/per-key accumulation order, and bitwise output. Reject if barriers, shared-memory use, occupancy, or timing erase the benefit.
- **R9 — Reproducibility:** Record source revision, checkpoint identity, build/compiler settings (including Metal fast-math), runtime flags, exact key count, output mode, memory footprint, swap before/after, and complete paired A/B samples. Launch model runs directly without `scripts/gpuq`; verify no other model process is active and preserve the engine's single-owner lock discipline.
- **R10 — Memory and scope:** Keep measured physical footprint within 24 GiB and swap growth at zero; keep the work single-user and within Rust + raw Metal.
- **R11 — Fail-first evidence:** For every test used to claim shader-path correctness, deliberately corrupt the path under test, observe a diagnosable failure, revert the corruption, and observe a clean pass. Record the mutation and failure mode. A CPU-reference test that calls a different entry point does not satisfy this requirement.
- **R12 — Honest continued optimization:** Report measured ceilings and remaining latency/traffic without weakening correctness restrictions or presenting theoretical roofline arithmetic as an achieved result. A measured ceiling does not satisfy either target and does not end the work; use it to choose the next safe optimization until both R4 targets pass.

## Acceptance criteria

- **AC1 — Reused baseline and pinned production path:** T0 cites the existing native-MTP baseline evidence and records the live dispatch/sampler paths. Do not repeat baseline benchmarks. Label the inherited 16k sampled baseline as 12.990 tok/s and the short measurements as approximate because they were not at exactly 512 keys. Candidate acceptance measures a sampled token with exactly 512 KV positions and exactly 16,384 positions; at 16,384 demonstrate 16,384 keys on full-attention layers and 1,024 on sliding layers. The two-token measurement must use an N−1 prompt because `decode_tok_s` excludes the first sampled token.
- **AC2 — Path-valid tests:** Every correctness assertion for a changed kernel passes a fail-first sabotage test against the exact production dispatch path, then passes cleanly after revert. The test fails with a useful diagnostic, not a crash or unrelated timeout.
- **AC3 — Bitwise correctness:** Candidate GEMV raw FP32 outputs and attention outputs match baseline bit-for-bit over the specified production shapes and boundary cases under production Metal compilation. Greedy token sequences match exactly. Sampled mode uses the same logits and sampler transition; fixed seed produces identical token IDs.
- **AC4 — Candidate benefit:** Each optimization is benchmarked alone against the inherited baseline evidence, using interleaved A/B/A/B kernel samples on identical real tensor shapes and rotating buffers where appropriate. Do not repeat the already-established model baseline. Keep a candidate only when the isolated result exceeds observed noise, has no spill/occupancy regression that explains away its result, and improves end-to-end chat candidate measurements. No predetermined gain is assumed.
- **AC5 — End-to-end target:** At exactly 512 and 16,384 KV positions before the measured sampled token, the median of at least five valid uninstrumented candidate samples meets R4; report spread and every sample. Reuse the established baseline evidence without rerunning its model measurements. Greedy correctness is separately verified. A missed target remains incomplete; measured ceilings inform continued optimization and are not target acceptance.
- **AC6 — Resource limit:** During acceptance runs, macOS physical footprint stays below 24 GiB and swap usage does not increase. Check with repository-approved measurement methods and preserve before/after values.
- **AC7 — Scope audit:** Source and runtime-path audit confirms R1, R3, R7, and R10. No sampler, vocabulary, or KV representation shortcut is introduced.

## Open questions

None requiring user decisions. T0/T1/T3 own the harness, coverage-domain, tensor-placement, and empirical-ceiling investigations; these are implementation tasks and do not weaken the two required throughput targets.
