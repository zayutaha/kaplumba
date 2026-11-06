# Splash IQ3_S: decode speed under the recommended sampling (sampled tg/s)

Date: 2026-11-06. Parent: [`../splash-iq3-sustained-42-47tps/`](../splash-iq3-sustained-42-47tps/).

## Why this spec exists

Every decode number reported in the parent spec through 2026-11-06 was **greedy** (temperature 0):
14.7–15.1 tok/s on the field-guide prose prompt. When the user ran the model with the model's
recommended sampling, through the new chat CLI, they measured **7.7 tok/s** on a 199-token paragraph. User
directive (2026-11-06): *tg/s is measured with the proper sampling from now on, not greedy decode.*
This spec redefines the metric, records what has been done so far, and plans the work for sampled tg/s.

## Goal

Raise **sampled tg/s** (decode tokens/s under the recommended sampling preset) for the pinned
Qwen3.8-Flash-Next IQ3_S target + DFlash draft on the 24 GiB M4 Pro. Keep output distribution-exact and
stay inside the user's fixed constraints. The parent's 42–47 tok/s band remains the
long-range target. Every number toward it is now a sampled number.

## Metric definition (binding)

- **tg/s** = `decode_output_tokens / decode_wall_ms` from native `/status` deltas (TTFT excluded),
  over ≥1,024 generated tokens on the field-guide PROSE prompt (`five_theories.PROSE`), non-thinking.
- **Sampling preset (non-thinking, default):** temperature 0.7, top_p 0.8, top_k 20, min_p 0,
  presence_penalty 1.5, repetition_penalty 1.0 (Unsloth Qwen3.8-Flash-Next model docs).
- **Thinking preset (secondary cell):** temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0.
- Fixed `seed` (42) per run, so that cache/IO-only changes can be checked by output hash.
- Greedy numbers may appear only as labelled diagnostics, never as the headline metric.
- Interleave A/B (A B A B), report medians with spread, and record swap Δ.

## Restrictions / non-goals

- **No quality loss.** A change may not alter the sampled output distribution. Cache, IO and memory changes
  must reproduce the seed-fixed output hash byte for byte. Draft/verify changes must be provably
  distribution-exact (standard speculative rejection sampling or equivalent), with an argument recorded.
- No KV quantization beyond the existing INT8 KV format; FP32 recurrent state; no target requantization.
- User constraints (2026-11-06): this 24 GB box, internal SSD only, ≤16 GB resident for the engine, no
  hardware purchase.
- One model process at a time. Every benchmark runs under
  `/usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock`.

## Requirements

- **R1:** A sampled benchmark harness: `bench/probe3.py` and `bench/samp_run.sh` (copies of
  `~/.kaplumba/scratch/bogus0/`), reporting tg/s, drafted/accepted tokens, tok/cycle, expert hit rate,
  MB/token, swap Δ and output hash.
- **R2:** A recorded sampled baseline (≥2 runs) and a determinism check (same seed gives the same hash).
- **R3:** Diagnose the greedy → sampled gap: acceptance per cycle, cycle time and penalty/sampler cost.
  Record each with numbers.
- **R4:** Every lever is A/B'd on sampled tg/s, with its exactness argument or hash.
- **R5:** The user-facing chat CLI (`~/.kaplumba/bin/splash-chat`) uses the same preset and the best
  verified engine config.

- **R6 (user, 2026-11-06, most important):** multi-turn conversation benchmark. A 6-turn chat
  (`bench/mt_probe.py`) with sampled decode. Report per-turn TTFT, new vs cached input tokens, prefill expert GB,
  tg/s, and token-weighted tg/s. tg/s targets apply to multi-turn, sustained and consistent across turns.
- **R7 (user, 2026-11-06):** TTFT < 500 ms for follow-up turns. A cold first prompt is bounded by SSD bytes:
  a 127-token cold prompt reads 30 GB of experts, ≥6.5 s at 4.6 GB/s. It is reported, not targeted at 500 ms.
- **R8 (user, 2026-11-06):** stretch goal 25 tg/s sampled. The measured clairvoyant ceiling at 16 GB is
  24.7 tok/s (greedy, perfect prefetch + Belady), so 25 requires a structural change.

- **R9 (user, 2026-11-06): memory must go down, never up.** Ceilings are decode resident ≤ 15.0e9 B
  and prefill peak ≤ 16.99e9 B (memory_actual), and every result reports them. A speedup that raises either
  ceiling is rejected (decode growth 9ae1b22 was +4% tg/s for +0.9 GB decode, so it was rolled back from the CLI).
  Freed memory is banked as a reduction.

## Acceptance criteria

- The sampled baseline and every subsequent lever are recorded in `implementation_notes.md` with medians,
  spread and hashes.
- Any claimed improvement beats the baseline by more than its run-to-run spread, on interleaved runs.

## Open questions

- Q1: Is the thinking preset a scored cell or only a diagnostic? (Assumed: diagnostic until the
  non-thinking cell improves.)
- Q2: Does the user accept output that differs token-for-token under a draft/verify change, as long as it
  is distribution-exact? (Assumed yes: standard speculative sampling is lossless in distribution. A cache
  change must still be hash-identical.)
