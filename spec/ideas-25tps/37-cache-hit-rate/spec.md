# 37 cache-hit-rate — raise expert-cache hit rate at the same memory, verified offline then A/B'd live
User 2026-11-15: research how to improve cache hit rate; deliver a verified, fully tested idea without asking.
## Why this matters (measured)
Cycle ~109 ms; GPU kernels ~40 ms; the rest is mostly blocked on demand expert reads with the SSD at its ceiling
(splash-gpu-step-diet c791f42f, splash-ssd-fill-gaps). Fewer misses = proportionally less wait.
Spec 17 (sim17.rb, trace-b0, 93 slots/layer): LRU 75.0%, Belady 87.6% → 12.6 pt headroom. LFU, hot-pin, layer-aware,
SLRU (−5.7% bytes), LRFU, ARC: none materially better than LRU. Spec 27: a 1-cycle Belady horizon captures little.
Engine policies today: ExpertCachePolicy.hpp {Arc, Lru, Lrfu}, default Lru; lookahead prefetch + per-layer slots ship.
## Goal
Find a replacement/admission policy that recovers a meaningful part of the Belady headroom online, implement it, prove it live.
## Restrictions
Same memory (same slot counts; any policy metadata <= 1 MB total). Output exact (policy only changes which bytes are resident).
No KV changes. One model process at a time. Policy must be online (no future knowledge beyond what the engine has at decision time).
## Phase A — offline (Haiku)
A1 Re-run sim17 baselines (LRU, Belady) on trace-b0 and a second trace (scratch/bogus0/trace1k or any other routes log) — reproduce 75.0/87.6.
A2 Implement in the simulator, each online and causal, with held-out evaluation (tune on first half, score second half):
   (a) Hawkeye-style: OPTgen replays Belady on a sampled history to label (layer,expert) accesses cache-friendly/averse;
       a small per-(layer,expert) counter table predicts; evict averse first, then LRU.
   (b) W-TinyLFU: count-min frequency sketch admission + small window LRU + main SLRU.
   (c) Reuse-distance predictor: per-(layer,expert) EWMA of reuse distance; evict largest predicted next-use (Mockingjay-like).
   (d) Prediction-aware protection: do not evict experts that the current cycle's draft rows / lookahead routes will use
       (only if the trace shows that information exists at decision time; otherwise skip with reason).
   Report hit %, demand MB/token, misses vs LRU, per policy, per trace, held-out.
A3 Pick the best. Gate to Phase B: >= +2.5 pt hit over LRU held-out on BOTH traces (~10% fewer misses), metadata <= 1 MB.
   If nothing passes: write a kill with the table (valid outcome) — and say how far each got toward Belady.
## Phase B — implement (Sonnet), only if A3 passes
B1 Worktree ~/.kaplumba/dev/wt-cachepol (branch agent/cachepol from current agent/stack). Add the policy to
   ExpertCachePolicy.hpp / SlotRecycler (or wherever eviction lives), env SPLASH_EXPERT_CACHE_POLICY=<name>, default unchanged.
B2 Unit test: policy on a tiny synthetic sequence matches the simulator decision-for-decision; sabotage (invert) must fail it.
B3 Greedy identity policy-on vs off, 2 prompts x 256 tok, + sabotage check.
B4 Live ABAB >= 3 pairs, 1024 sampled tok, seed 42, prod config: tg/s medians+ranges, resident hit %, demand MB/cycle,
   phys_footprint bytes.
B5 Keep if tg/s median >= +5% with non-overlapping ranges (or hit-rate gain confirmed live and tg/s >= +3% with
   non-overlapping ranges — report honestly), footprint not up. On keep: make it default in agent/stack, deploy
   ~/.kaplumba/bin/stack/splash with a backup, and set it in ~/.kaplumba/bin/splash-chat (backup).
## Acceptance
A: sim table + decision. B: identity pass, ABAB numbers, deploy or kill.
