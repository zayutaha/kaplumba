# spec/ideas-25tps/49 — prefill 465 tok/s on long pastes, follow-up TTFT < 500 ms

## Goal

Make prompt reading (prefill) fast in the production Splash engine
(Qwen3.8-Flash-Next IQ3_S, 512 experts/layer, 10 per token, 48 layers, 50.29 GB of
routed-expert weights on SSD, ~8.2 GB expert arena resident) on the M4 Pro 24 GB:

1. **Long pastes (≥5k new prompt tokens): prefill ≥ 465 tok/s** end to end.
2. **Follow-up messages (~40 new tokens, earlier turns cached): TTFT < 500 ms.**

Metric targeted: **pp/s and TTFT**. tg/s and memory are guard metrics (must not regress).

Baseline (measured 2026-11-16, production launcher env, spec 48 harness, evidence/t5g A arm):
follow-up turns of 41–49 new tokens (cached 418/841/1267) → TTFT 4.0 / 4.4 / 4.9 s; first turn
37 tokens → 4.1 s. Spec 42: 892-token prompt 53.9–58.6 s (~16 tok/s); 5 rows per prefill command
because rows are bounded by `(minSlots − margin)/expertsPerToken` (RuntimeArenas.hpp:111).

## Non-goals / restrictions (user directives — none may be relaxed)

- **No quality loss.** Output must be identical to the current engine (greedy token identity on
  the test prompts; same math, only reordering of exact computations; any rounding-level
  difference must be measured and reported, never assumed).
- **No quantization / precision change** of weights, KV, state or activations. No skipping or
  pruning experts, no top-k reduction, no approximate routing.
- **Memory must not increase** — idle and peak `phys_footprint` (via `/usr/bin/time -l` or the
  engine's ProcessFootprintGuard sampler log) not above baseline. The 18 GiB footprint guard stays.
- **No new or external hardware**, no cloud (AGENTS.md §8).
- **No "read while typing"** — user declined; the clock starts when the request is sent.
- No change to the sampling preset (temp 0.7, top_p 0.8, top_k 20, presence_penalty 1.5).
- No tg/s regression beyond run-to-run spread (ABAB, ≥3 reps).
- Allowed by the user (2026-11-16): during a long prefill the resident decode cache may be
  evicted/overwritten (same total memory); the first decode tokens after it may be slower.
- One model process at a time; never wrap model runs in `lockf`; run directly.

## Requirements

- R1 **Baseline + floor.** On the production env, measure for (a) a 40-token follow-up after a
  cached history and (b) a 5k and an 8k-token paste: TTFT, prefill wall, SSD bytes read during
  prefill, unique experts touched per layer (and how many were already resident), GPU busy time.
  Derive the physical floor: `missed_bytes / measured_SSD_GB_per_s` and GPU compute floor.
  Report whether 465 tok/s and 500 ms are physically reachable before building.
- R2 **Expert-major prefill.** A prefill command is no longer limited to
  `(minSlots−margin)/expertsPerToken` rows. Per layer, the command routes all its rows, then runs
  the routed experts in sub-batches that fit the layer's slots, each expert's weights read from
  SSD **at most once per layer per command**, accumulating each row's MoE output exactly as the
  current kernel does (same reduction order per row, or a proven-identical order).
- R3 **Overlap.** Reads of sub-batch k+1 overlap GPU compute of sub-batch k (double buffering
  inside the existing slot pools; no new arena).
- R4 **Long-paste streaming.** For prompts above a threshold, prefill may take over the whole
  expert arena as a streaming buffer (user-approved eviction), restoring normal decode-cache
  operation afterward; memory unchanged.
- R5 **Follow-up path.** A ~40-token follow-up runs as one command (or the fewest possible),
  with the layer-serial latency (route → read → compute) minimized; fixed per-request overheads
  (e.g. per-request `qwen-shared-prefill` 389.7 MB / `qwen4-prefill-scratch` 101.9 MB allocation
  seen in server.log) measured and removed if they cost TTFT, without raising idle memory.
- R6 **Exactness gate.** Greedy token identity vs baseline on ≥4 prompts (incl. a 5k paste and a
  4-turn chat), plus a sabotage check proving the identity test can fail (AGENTS.md §3).
- R7 **Measure & deploy.** ABAB ≥3 reps for: 40-token follow-up TTFT, 5k/8k paste pp/s, sampled
  tg/s (4-turn harness), peak/idle footprint. Deploy to `~/.kaplumba/bin/splash-chat` only if
  gates pass, with backups.

## Acceptance criteria

- A1 5k-token paste: median prefill ≥ 465 tok/s (prompt tokens / prefill wall), 3 reps; 8k reported.
- A2 40-token follow-up (≥400 cached tokens): median TTFT < 500 ms, 3 reps.
- A3 Greedy identity PASS on all test prompts; sabotage shown to fail it.
- A4 Footprint (idle and peak) ≤ baseline; tg/s within spread of baseline.
- If R1 proves A1 or A2 physically unreachable, the spec reports the measured floor and the best
  achieved number; the coordinator reports this to the user — no rule is bent to hit the number.

## Open questions

- Q1 SSD read throughput achievable for expert-major sub-batch reads (large sequential per-expert
  reads, ~2 MB each) vs the decode pattern — measured in T0.
- Q2 GPU throughput of the routed-expert kernel at large row counts (is compute the 465 floor?).
