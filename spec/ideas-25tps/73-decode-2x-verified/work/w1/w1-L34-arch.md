# w1-L34-arch — L34 information bound, archaeologist stance

## Verdict on L34 ("is 2x possible within the rules?")
No — not from the byte side at 2362 slots. The clairvoyant byte bound is already measured and already compiled into the shipped engine, and it is ~19.0 tok/s at today's overlap, not 24.4.

- Belady@2362 = 74.2% hit vs LRFU/live 52.0% (FACTS:14,91). Misses/token = 409×0.258 = 105.5; ×2.405 MB = **254 MB/token** (FACTS:36-38, ✔ DERIVED).
- At today's shape (G=32.73 ms, R=4.84 GB/s, f=0.301, τ=2.055; FACTS:131-132,15) that is **19.0 tok/s** (FACTS:143). 24.4 needs ≤185 MB/token at h=0 (FACTS:33) — below Belady, therefore unreachable by any replacement policy.
- The only way Belady's 254 MB/token reaches 24.4 is if the *other* lever moves: at h=1, R=6.69, f=0.30 the required bytes are 392 MB/token (FACTS:144), so 254 clears it — my DERIVED wall = 254e6×2.055×0.699/6.69e9 = 54.6 ms/cycle → 37.7 tok/s. But h is explicitly **uncalibrated** (FACTS:136) and Belady is clairvoyant. Realizable replacement + uncalibrated overlap is a *combined* bet, not a byte-side fact.
- Caveat the oracle replays a **greedy** route trace (ExpertOracle.hpp:4), while the spec's metric is sampled multi-turn; the bound is strictly for the greedy routing distribution.

---

### IDEA 1 — Shipped clairvoyant oracle is the information-bound meter (use offline; never ship it)
- lens / stance: L34 / archaeologist.
- mechanism: `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/model/ExpertOracle.hpp:3-8,29-125` + `runtime/model/ExpertStore.cpp:3778-3787` + `runtime/model/SlotRecycler.hpp:124-129` + `runtime/model/SlotRecycler.cpp:145`. Three flag-gated-off knobs: `SPLASH_EXPERT_ORACLE_ROUTES` (replay exact future routes from routes.jsonl), `SPLASH_EXPERT_ORACLE_EVICT` (Belady victim = farthest next use), `SPLASH_EXPERT_ORACLE_PREFETCH[_ALL]` (prefetch next route's non-resident experts; ExpertStore.cpp:1117-1129,2148,3519). It is a **complete, compiled, unused** implementation of "what any real policy could reach" (ExpertOracle.hpp:5-7). At 10.7 GB the equivalent offline sim already exists: Belady 74.2% vs LRU 53.0%/LRFU-live 52.0% (FACTS:91,14).
- exact because: it is deliberately NOT exact-as-shippable — it uses future knowledge. It changes only residency and read *timing*; routing, weights and verify are untouched (ExpertOracle.hpp:7-8). Its value here is as a measuring instrument for the bound, not a product change.
- memory delta: 0 MB (offline only; flags stay off in the product).
- gain arithmetic: 254 MB/token (DERIVED FACTS:36-38) → 19.0 tok/s at h=0/R=4.84 (FACTS:143); → ~37.7 tok/s at h=1/R=6.69 (DERIVED, uncalibrated h). Gap to 24.4 at h=0 is 5.4 tok/s that **no** 2362-slot policy can close on bytes alone.
- dead-list check: cache-policy simulators 17/22/27/28/46/47 ran at 93 slots/@15 GB on a now-deleted trace (FACTS:98); README.md:17 "cache-policy-simulator DONE — LRU 75%, Belady 87.6%". Changed condition: the 10.7 GB `routes.jsonl` now exists (FACTS:101) AND the oracle is compiled into the shipped binary (ExpertStore.cpp:3778). This is not re-proposing a killed policy — it is re-running a shipped diagnostic on the new trace.
- cheapest offline test: run the existing 69 cache sim on `69…/t3/oracle/routes.jsonl` at 2362 slots with Belady and LRU; Belady 74.2% is already on disk (FACTS:90-91). No model load.
- confidence: high — the bound is both measured and source-verified in the shipped tree.

### IDEA 2 — Active expert-predictor admission: flag is real, its checkpoints are not (KILL)
- lens / stance: L34 / archaeologist.
- mechanism: `SPLASH_EXPERT_PREDICTOR_ADMISSION` (ExpertStore.cpp:3777,3789-3795) → `planCandidateAdmissions` (ExpertStore.cpp:2458-2486): rank predicted experts against resident/in-flight masks and admit up to `SPLASH_EXPERT_PREDICTOR_ADMISSION_EXPERTS`=8 (default) within `..._BYTES`=256 MB (default, cap 4 GB). Predictor `ExpertPredictor.cpp:184-205` loads `block-N-rank-8-rw-10.ckpt`, fanout ≤128 (`:31`), quant bound to IQ2_XS/Q2_0/IQ3_S (`:214-215`); shadow mode `SPLASH_EXPERT_PREDICTOR_SHADOW_FANOUT/_DIR/_IDENTITY` (`:192-216`). This is the non-clairvoyant attempt to close the 52%→74.2% hit gap toward the Belady bound.
- exact because: admission/prefetch changes only residency and read timing, never routing, weights or verify (same invariant stated for the oracle at ExpertOracle.hpp:7-8). Would be exact if the checkpoints existed.
- memory delta: +256 MB default (ExpertStore.cpp:3792), up to +4 GB. Must be carved out of the 10.7 GB arena/staging — which *shrinks* the 2362-slot cache and lowers the Belady bound it is trying to approach. Net effect unmeasured.
- gain arithmetic: to reach even the h=1/R=6.69 byte threshold of 392 MB/token (FACTS:144) needs −81 MB/token from 472.6 (FACTS:14) = +8.3 pt hit (DERIVED: 81 / (409×2.405/100)). The full Belady gap is +22.2 pt. The killed Markov predictor's ceiling was 79% recall at 128 candidates (README.md:29) — recall is not hit-rate delta; no hit measurement at 2362 exists (NOT FOUND).
- dead-list check: KILLED — "Markov expert predictor (79% recall only at 128 candidates, spec/splash-expert-cache-99-research)" (README.md:29); also "token-table prefetch … no gain" (README.md:15). Changed condition that would revive it: **none found**. `find ~/.kaplumba -name '*rank-8-rw-10*'` → NOT FOUND (no checkpoints on disk); fanout ceiling still 128; training a predictor is forbidden by spec.md:19/30. Do not pursue.
- cheapest offline test: none possible without checkpoints; if supplied, sim `routes.jsonl` at 2362 slots measuring hit delta, not recall.
- confidence: high (kill) — mechanism is half-built and its required data is absent.
