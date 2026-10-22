# T15 — K4 long-prefill Direct-A screen

The existing 64x64/8SG Direct-A K4 tile is bit-exact on the verified
checkpoint at every tested long-prefill length and improves model-forward
prefill throughput by 8.5–11.0% in forced release A/B/A screens. It does not
become a product default: the near-20k candidate run left 57.8 MB of the hot
weight set unlocked, and this test does not prove normal interactive-chat
admission or visible TTFT.

## Test and exactness

The ignored release harness is
`crates/engine/tests/k4_direct_a_long_prefill.rs`. It tokenizes one repeated
fixture and forces the existing K4 32x64/4SG route (variant 7) for A or K4
64x64/8SG Direct-A (variant 12) for B. The producer asserts the actual last
dispatched variant, captures every materialized FP16 output-logit bit, and
times only `TextModel::forward_buffer_into_vec`. Each prompt starts with a
fresh model/cache. It does not include CLI rendering, chat prefix/cache work,
streaming, or first-visible TTFT.

Release test executable SHA-256:
`0a620d2a0291215c3319796877b2d6983b1ffd08e9ad32d61bd0b49b63f405c4`.

At 1,024, 2,048, 8,192, 16,000, and 19,872 input tokens, the no-model evidence
comparator found identical input IDs and exact logit vectors for A and B. The
candidate route ID was 12 at every length. The 19,872 case reserves 128 tokens
within the 20,000-token conversation ceiling. Full arrays and per-run elapsed
time are retained in `release-*.json`.

The comparator also received a fail-first route mutation: changing the stored
candidate dispatch ID from 12 to 7 failed at the route assertion (`left: 7,
right: 12`). The existing `k4_64x64_direct_a_preserves_bits_on_query_and_projection_tails`
kernel test passed on all checkpoint projection shapes and tested query/K
tails. Earlier T5g13's actual Direct-A row-stride mutation failed its raw-bit
test before restoration; see
`spec/4bpw-long-context-ttft/implementation_notes.md` and its T5g13 evidence.

## Release A/B/A results

All measurements used the same optimized test executable, checkpoint, tokenizer
fixture, query count, and a 20,000-token context ceiling. Every load used
`KAPLUMBA_FORCE_LOAD=1` through `scripts/gpuq try --` after a GPUQ status check.
The admission estimate reported `safe_context=0`; forced loading was intentional
under the user's instruction. A is the existing 32x64/4SG tile, B is existing
64x64/8SG Direct-A.

| Input tokens | A/B/A forward ms | A/B/A prefill tok/s | B gain | Baseline A/A drift |
|---:|---:|---:|---:|---:|
| 1,024 | 14,486.7 / 13,039.4 / 14,471.5 | 70.69 / 78.53 / 70.76 | +11.04% | −0.10% |
| 2,048 | 30,155.1 / 27,304.5 / 30,140.5 | 67.92 / 75.01 / 67.95 | +10.41% | −0.05% |
| 8,192 | 130,929.8 / 119,615.6 / 131,187.7 | 62.57 / 68.49 / 62.44 | +9.57% | +0.20% |
| 16,000 | 275,266.2 / 252,858.7 / 275,135.5 | 58.13 / 63.28 / 58.15 | +8.84% | −0.05% |
| 19,872 | 354,111.7 / 326,474.0 / 354,323.0 | 56.12 / 60.87 / 56.08 | +8.50% | +0.06% |

The candidate gain declines gradually with context but remains above the 5%
minimum in this screen. A/A controls are tight. The longer samples overlap
variable host memory pressure: GPUQ snapshots showed roughly 3.1–4.0 GiB system
swap during the sequence. On the 19,872-token candidate load, `mlock` returned
`EAGAIN` for 57,819,136 B, leaving those pages evictable; the immediately
following baseline locked all 16,059,351,040 B. Therefore the 19,872 candidate
throughput is a forced diagnostic with incomplete pinning and is not evidence
for enabling this tile at 20k. The four shorter-context candidate loads passed
their selected K4 tile route and exactness checks; the logs did not capture
per-process swap.

No GEMM shader arithmetic, dispatcher default, CLI route, scratch size, weight
format, or lock behavior changed. Keep Direct-A forced/test-only pending a
candidate run that retains the complete hot lock set and separate chat/TTFT
qualification. No 20k memory-fit or TTFT claim is made.

## Reproduction and fail-first check

```sh
cargo test --release -p kaplumba-engine --test k4_direct_a_long_prefill --no-run
KAPLUMBA_DIRECT_A_BASELINE_EVIDENCE="$PWD/spec/4bpw-load-pressure-and-speed/evidence/t15/release-8k-a1.json" \
KAPLUMBA_DIRECT_A_CANDIDATE_EVIDENCE="$PWD/spec/4bpw-load-pressure-and-speed/evidence/t15/release-8k-b1.json" \
cargo test --release -p kaplumba-engine --test k4_direct_a_long_prefill \
  full_model_long_prefill_logits_match_exactly -- --exact
```

For a model run, set `KAPLUMBA_FORCE_LOAD=1`,
`KAPLUMBA_CONTEXT_LIMIT=20000`, `KAPLUMBA_TEST_MODEL`,
`KAPLUMBA_DIRECT_A_QUERY_TOKENS`, `KAPLUMBA_DIRECT_A_EVIDENCE_OUT`, and choose
`KAPLUMBA_DIRECT_A_ROUTE=baseline` or `direct-a`. Run `scripts/gpuq status`
before each load and invoke the ignored `emit_full_model_long_prefill` test via
`scripts/gpuq try -- cargo test --release ... -- --ignored --exact
emit_full_model_long_prefill --nocapture --test-threads=1`.
