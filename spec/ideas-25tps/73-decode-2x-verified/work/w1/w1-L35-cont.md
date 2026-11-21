# w1-L35-cont — Literature (exact MoE offloading), stance = contrarian

Verdict: **the exact-MoE-offloading literature contributes at most one live idea, and it is not a cache idea.**
The whole "serve more experts from RAM / predict which to fetch" branch of the literature is mathematically capped
below the target. One conditional idea survives (pipelining for overlap); it maps to frame lever **h**, not to hit rate.

## Frame attack (what must be true, and the number that kills it)

Target 24.4 tok/s = 41.0 ms/token (FACTS.md:32, ✔) = ~84.2 ms/cycle at τ=2.055 (DERIVED: 41.0×2.055).
Today 168.2 ms/cycle (FACTS.md:15, ✔) — the cycle must roughly halve.

1. **The cache branch is impossible by construction.** The best *offline* policy at 2362 slots, Belady 74.2% hit,
   gives ≈254 MB/token and ≈19.7 tok/s (FACTS.md:36-38, ✔); re-running the calibrated frame gives
   `Belady 74.2% (x=253.8) 19.02 tok/s` (`python3 model/frame.py`, output reproduced this session).
   No online literature policy can exceed its own offline optimum, so MoE-Infinity / ProMoE / Fiddler /
   MoE-Lightning / EdgeMoE, *insofar as they work by improving hit rate*, are bounded at ≤19.0 tok/s —
   **5.4 tok/s short of target before any implementation cost**. A prior spec reached the same verdict from
   different constants: "2x is NOT reachable under the user's constraints" (67-decode-2x/spec.md:16) and
   "Prediction/prefetch is exhausted: specs 05/09/11/14/36/38/39/46" (67-decode-2x/spec.md:19).

2. **The bytes floor beyond Belady is unreachable on the hit-rate axis.** 24.4 needs ≤185 MB/token
   (FACTS.md:33, ✔) but Belady's floor is 254 MB/token — a further ÷1.37 that no replacement, locality grouping,
   or prefetch can deliver. It must come from bytes-per-miss, τ, f, R or h.

3. **The angle everyone missed:** run the frame's own lever table (`model/frame.py:37-41`, output reproduced).
   With the *calibrated* constants (G=32.73 ms, R=4.84 GB/s, f=0.301, τ=2.055; FACTS.md:131-132, ✔):

   | lever | tok/s |
   |---|---|
   | BASE | 12.19 measured (11.88 model) |
   | h=1 (hide all fixed work) | 14.65 |
   | R=6.69 | 15.31 |
   | h=1 + R=6.69 | 20.25 |
   | h=1 + R=6.69 −12.4% bytes | 23.12 |
   | Belady alone | 19.02 |
   | Belady + h=1 + R=6.69 | **37.71** |

   (all table numbers DERIVED from `model/frame.py`, whose overlap extension is explicitly **NOT calibrated**,
   FACTS.md:136; h is unmeasured.) The binding constraint is **not** cache quality — with overlap and full SSD
   rate the requirement relaxes from 174 MB/token (h=0,R=4.84) to 392 MB/token (h=1,R=6.69;
   `model/frame.py:29-35`, output reproduced), which current LRU (~462 MB/token, DERIVED from FACTS.md:14,91)
   nearly meets. So literature's only non-dead contribution is the family that attacks **h**: scheduling /
   pipelining (ExpertFlow, Klotski, MoE-Lightning's chunked pipeline, Fiddler's CPU-GPU orchestration).
   The gating measurement is exactly the one FACTS says is missing: **SSD busy % at 10.7 GB is NOT measured**
   (FACTS.md:148-149). o≈0 today (FACTS.md:133).

## Literature family disposition (why ≤1 idea)

- Prediction/prefetch locality (MoE-Infinity, ProMoE, MoE-Lightning, DAOP): dead 05/09/11/14/36/38/39/46 and 72
  D30 (FACTS.md:114,121; 72-sixteen-live-tests/tasks.md:30-33). D30 is the sharpest: prefetch raised hit +5 pt,
  tok/s flat — host stage not bottleneck.
- Replacement / locality-aware caching (MoE-Infinity expert groups, Fiddler hot-set, Hawkeye-style): dead
  (FACTS.md:115; README.md:11,17,28-30) and bounded by Belady 19.0 anyway.
- Sub-expert / fine-grained offload (fMoE, PowerInfer-2 neuron level): = L05; experts are dense (top_k 10/512,
  FACTS.md:66), no intra-expert sparsity to exploit; per-projection cache D10 killed
  (70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:121-125).
- Bitwidth adaptation (EdgeMoE): quantisation change, forbidden by spec.md:28-29 and WORKER-RULES §4.
- Multi-batch pipeline (Klotski): single-user chat, no batching (AGENTS §8).
- Windowing / row-column bundling (LLM-in-a-flash): = L20 / P21, "read expert once" killed
  (SIXTY_SHORTLIST.md:125). Survives only as the overlap mechanism below.

---

### IDEA Overlap the fixed GPU work with in-flight expert reads (literature pipelining → frame lever h)
- lens / stance: L35 literature / contrarian. Named for ExpertFlow / Klotski / MoE-Lightning chunked pipelining,
  but the contrarian point is that this is a *scheduling* idea, not a cache idea — and it is the only literature
  family that touches the term that actually binds (h).
- mechanism: In Runtime/ExpertStore, issue the next layer's expert read-ahead (already present as 1-layer lookahead,
  FACTS.md:80) at GPU-kernel submission of the current layer rather than after it completes, so the ~140 ms/cycle
  SSD time covers part of the 32.73 ms/cycle fixed GPU+host work (G, FACTS.md:131). Keep the demand-first deadline
  discipline (FACTS.md:84) and the existing PREFETCH_LIMIT 10 so no extra bytes are issued. Instrument with the
  shipped `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (ExpertStore.cpp:100, FACTS.md:149) to measure the
  overlap directly. This changes *when* bytes are read, not which bytes.
- exact because: only the timing of read issuance and compute invocation changes; routing, the verify row set, the
  per-expert weights, and the fixed combine order are untouched. No expert is skipped, no candidate is reweighted,
  no format changes — greedy tokens and the sampling distribution are identical by construction.
- memory delta: 0 MB. Reuses the fixed 0.220 GB staging lane and the existing arena; in-flight reads are capped at
  today's PREFETCH_LIMIT 10. Total stays ≤10.7 GB (FACTS.md:50-62).
- gain arithmetic: h: 0→1 gives 12.19→14.65 tok/s (`model/frame.py`, DERIVED from FACTS constants; extension
  NOT calibrated, FACTS.md:136). h=1 + R=6.69 → 20.25; h=1 + R=6.69 −12.4% bytes → 23.12 (same command output).
  Requirement at τ=2.055, f=0.301 relaxes from 174 MB/token (h=0,R=4.84) to 392 MB/token (h=1,R=6.69), i.e.
  above current-LRU ≈462 MB/token only after the unused-prefetch cut; Belady + h=1 + R=6.69 = 37.71 tok/s
  (DERIVED). **Honest ceiling: this idea alone is +2.5 tok/s, not the +12.2 needed.** It is necessary-but-not-
  sufficient and must stack with L17/L20/L32/R-levers.
- dead-list check: closest kills are "deeper lookahead chain" / "wavefront verify" (FACTS.md:116), 72 D30
  (FACTS.md:121; tasks.md:30-33), and P21 "read expert once" (SIXTY_SHORTLIST.md:125). Changed condition: those
  killed *verify-row* lookahead and PLE gather, not overlap of GPU kernels with SSD reads; and the specific gate
  for this idea — SSD busy % at 10.7 GB — is explicitly NOT MEASURED (FACTS.md:148-149). If the census shows the
  SSD already ~100% busy during GPU kernels, h is unattainable and this idea dies too.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers, FACTS.md:101-103) plus any
  saved `SPLASH_EXPERT_SLOT_TRACE` read_start/finish timeline; compute per-cycle SSD busy % and the interval
  between read completion and the first dependent GPU kernel. No model load. Gate: if busy % ≥ ~95% already, KILL;
  if there is a ≥10 ms/cycle window where the SSD is idle but GPU kernels run, the h lever is real.
- confidence: med — exactness and memory are trivially satisfied, but h is uncalibrated, the engine may already
  overlap (1-layer lookahead exists), and the gating measurement is missing.

**No further literature ideas.** Every other named offloading paper reduces to a dead policy or a forbidden
format change (disposition above); proposing them would violate WORKER-RULES §7. The sole literature contribution
that is both exact and untried is the overlap/pipelining idea above, and even it is bounded at +2.5 tok/s — the
remaining ~9.7 tok/s must come from frame levers R, f and bytes-per-token, which belong to other lenses.
