# T12 — Deferred decode submission

## Decision

Keep the existing 500-dispatch deferred cap. A temporary cap-250 override
produced the same greedy logits and seeded sampled replies, but its one B
measurement did not establish a durable decode gain. It added 120 command
buffers per 32-token turn (and 52 on the 13-token follow-up), so the extra
submission work is not justified by the small observed rate differences. The
runtime override was removed; the default cap, deferred staging gate, queue
order, and pending-buffer bound remain unchanged.

## Exactness and lifecycle

The ignored checkpoint-backed test ran the same prefill and five decode steps
at caps 500, 250, and 500. It compared every materialized FP16 logit at every
step and passed bit for bit. The first step follows the synchronous sparse
embedding path; the next four steps use deferred row staging. The short and
long-history interactive CLI runs used temperature 0.7 and seed 42. Their
sampled replies and turn boundaries matched after timing/rate fields were
normalized.

The existing deferred Metal tests passed (5/5): buffers stay unsubmitted until
the exact input row is staged, terminal submission completes all rolls,
abandon discards work, the 32-buffer ceiling is enforced, and the default
decode-sized forward stays beneath it. The full `multi_turn_chat` and TTFT
probe test binaries passed. A focused source-path test also verifies that
cancellation waits for submitted work and that a pipelined output error drains
and retracts the pending forward, resets KV state, and invalidates the turn
cache. Mutating the terminal path to submit deferred
buffers before checking the staging gate made
`deferred_rolls_stay_unsubmitted_until_terminal_commit` fail on the expected
`NotEnqueued` assertion. Removing cap routing made the focused source-path
test fail, and changing the public production wrapper away from `None` also
failed its default-route assertion. Removing the cancellation wait failed the
cancellation cleanup assertion. Raw failure logs are stored beside this
summary.

## Short-context A/B/A

Each process loaded the verified Gxma 4-bit checkpoint with the ordinary
desktop workload, `--max-new-tokens 32`, seed 42, temperature 0.7, and the
opt-in decode timeline. The prompt had 24 tokens; all turns generated 32.

| Cap | Decode rate | TTFT | Command buffers | Dispatches |
|---:|---:|---:|---:|---:|
| 500 A1 | 13.85 tok/s | 507 ms | 163 | 58,559 |
| 250 B | 14.04 tok/s | 509 ms | 283 | 58,559 |
| 500 A2 | 14.02 tok/s | 505 ms | 163 | 58,559 |

Cap 250 was 0.02 tok/s above A2 and within the 0.17 tok/s A/A spread. Prefill
was 506.286/508.791/504.337 ms, so the small TTFT fluctuation is unrelated to
the decode cap.

## 7.2k-history A/B/A

The first rendered prompt had 7,213 tokens and generated 32 tokens; the second
turn began at context 7,244 with a 19-token prefill and stopped after 13
generated tokens on EOS. All sampled output matched.

| Cap | First-turn decode rate | Follow-up decode rate | Command buffers (turn 1 / 2) |
|---:|---:|---:|---:|
| 500 A1 | 12.78 tok/s | 12.39 tok/s | 159 / 91 |
| 250 B | 12.90 tok/s | 12.40 tok/s | 279 / 143 |
| 500 A2 | 12.82 tok/s | 12.38 tok/s | 159 / 91 |

First-turn A/A spread was 0.04 tok/s and follow-up spread 0.01 tok/s. Cap 250
was 0.08 tok/s above A2 on the first turn and 0.02 tok/s above it on the
follow-up. These single B observations are too small to distinguish from the
box's known run-to-run variation. The global memory gate was unmet in every
timeline; these rates are pressure-limited and do not qualify a speed gain.

Pre-run GPUQ snapshots and complete stdout/stderr are archived here. The
candidate runs confirm 500 and 250 were actually selected through their
observed `dt_dispatch_cap_max` values. The release binary was rebuilt after
removing the temporary runtime override before its candidate-run hash was
captured, so that original binary hash is unavailable. The final no-override
binary is not presented as the candidate executable identity; this is a
reproducibility limitation of the archived timing experiment.

## Commands

Release build:

```text
cargo build --release -p kaplumba-cli
```

Checkpoint exact-logit comparison:

```text
KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" scripts/gpuq try -- cargo test -p kaplumba-engine --lib model::deferred_sparse_dispatch_cap_tests::deferred_decode_caps_preserve_every_step_logit_bit -- --exact --ignored --nocapture --test-threads=1
```

Interactive measurement command shape (cap and input varied by run):

```text
KAPLUMBA_DECODE_TIMELINE=1 KAPLUMBA_DEFERRED_SPARSE_DISPATCHES_PER_BUFFER=250 scripts/gpuq try -- ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" --chat --temperature 0.7 --seed 42 --max-new-tokens 32 --metrics
```

The production override was removed after the experiment. The private
per-call cap parameter remains only to compare exact logits in the ignored
test; normal chat always passes no override and uses 500.
