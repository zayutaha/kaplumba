# L08 — Prefill/decode interplay inside a turn — stance: literature

## Why this lens cannot deliver 2x (bound first)

The cost at reply start is real and MEASURED: at the 10.7 GB config the first 64 tokens of
follow-up turns are **5–12 pt below steady-state hit, median −6.9 pt** over 12 observations
(`/Users/zayaantaha/.kaplumba/dev/wt-70-t14/out/R0-verdict.md:9-11,55-58`). The mechanism is visible in
source: a long prefill chunk routes ≥3× the experts in a block, i.e. **nearly every expert**, so a
single long prompt churns the whole 2362-slot shared pool (`ExpertStore.cpp:447-457`; kLongChunkRoutes=3
at :450). That is exactly what L08 asks about.

But the addressable slice is tiny. Oracle ceiling: close the −6.9 pt gap fully for the 3 follow-ups'
first 64 tokens (192/1377 tokens = 13.9%): miss fraction those tokens 48%→41.1%, bytes 472.6→~404.5 MB;
weighted MB/token 472.6−0.139·68.1 = **463.1 MB/token**; via FACTS §Speed relation
(14.76+0.142·MB, `FACTS.md:20-24`) → 80.6 ms/token → **12.41 tok/s, +1.8%**. DERIVED. This is inside
run-to-run spread (FACTS:12). Consistent with the global bound: even perfect Belady at 2362 slots is
only ≈19.7 tok/s (`FACTS.md:36-38`). L08 is a stackable *minor*, not a path to 24.4.

---

### IDEA I4-style phase-tagged eviction: demote prefill fills to evict-first

- lens / stance: L08 (prefill/decode inside a turn) / literature — `lean-qwenflash/qwen38-flash-offload`,
  a real SSD-expert-offload engine on disk (exllamav3 lineage), ships this default-on as flag **I4**:
  `if (phase == "pf" and self.pf_transient): for k in nv: lru.move_to_end(k, last=False)`
  (`reference/lean-qwenflash/qwen38-flash-offload/qwen38/nv_tier.py:596-601`; default
  `QWEN38_NV_PF_TRANSIENT=1` at `:461`). Our engine has no such phase tag: LRFU scores all fills alike
  (`ExpertStore.cpp:1099-1100,3901`).

- mechanism: Tag each arena slot with the `MoePhase` of the load that filled it — the phase is already
  available at the store's access point (`ExpertStore.cpp:1502`, `:475-477` static_assert Prefill=0 /
  Decode=1). When a **prefill** miss fills a slot, seed its LRFU score to the recycler's minimum
  (analogue of `move_to_end(last=False)`); decode fills keep the normal score. Over a long prefill,
  victims are then other prefill fills, so experts resident from the *previous* decode survive the
  prompt and the reply starts warm. One bit per slot (2362 bits) reusing the existing generation/
  score fields (`ExpertStore.hpp:247`). Flag-gated, default off until accepted.

- exact because: eviction order selects *which bytes are resident*, never which expert is routed or
  which weights are read — a miss just triggers the same `pread`+repack path. No output-dependent
  branch reads the LRFU score. The reference engine asserts bit-exact output for its offload cache in
  both phases (`reference/omlx/docs/MoE_Expert_Offload.md:254-259`; qwen38 `test_moe_offload`).
  Risk to check: no timing/deadline fallback may key off the extra misses.

- memory delta: **0 MB** total (a per-slot phase bit; no buffer, no arena growth). Peak footprint and
  Cached Files unchanged.

- gain arithmetic: Oracle for L08's slice = +1.8% / +0.22 tok/s (DERIVED above, using MEASURED
  −6.9 pt from R0 verdict:55-58 and MEASURED 472.6 MB/token from FACTS:14). Realisable fraction is
  unknown — the closest measured intervention (protect-decode) moved first-64 hit by ≤2 pt, so a
  plausible realised gain is **0 to +0.2 tok/s (GUESS)**, i.e. inside spread. Even 100% success is
  12.41 tok/s, not 24.4.

- dead-list check: closest kills (a) **P23 / 45(a) / 70 R10a protect-decode** — MEASURED dead, 8.65
  vs 8.80 tok/s (−0.15, inside spread), first-64 hit Δ≤2 pt, TTFT +12.7% (`SIXTY_LOG.md:455-460`,
  `w0-F8b-a.md:10`, R0 verdict:12-14). **Changed condition:** protect-decode reserved N slots
  (capacity partition, hence TTFT guardrail breach); I4 demotes scores in a *unified* pool, reserves
  nothing, and never changes TTFT read volume — a different mechanism. (b) **38 eviction predictors** —
  prefill-topic WORSE −1.3/−0.9 pt, co-activation +0.6 pt (`w0-F8a-a.md:100`); I4 is not a next-use
  predictor, it is a phase tag, so no per-expert prediction is involved. (c) **LRFU/hot-pin/frequency**
  replacement killed in sim and live (`FACTS.md:114-115`); I4 does not change the policy, only the
  initial score of one class of fill. Verified absent by grep of the whole dead report set for
  "prefill fills evicted first / prefill transient / decode working set" — no prior record.

- cheapest offline test: replay `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (592 cycles×48
  layers, 4 requests, `inverse` gives arena slot/kNoSlot) with a 2362-slot simulator, two policies:
  LRFU vs LRFU+prefill-demote. Score = kept-hit of the **first 64 rows of cycles that begin a new
  turn** vs steady-state hit; report hit delta and bytes/token delta. Sabotage: invert the demotion
  (promote prefill fills) and confirm the sim's first-64 hit does not improve. No model load, no build.

- confidence: **low** — the mechanism is shipped and default-on in a real engine and the cold gap is
  measured, but its oracle ceiling here is only +1.8%, the closest measured relative (protect) was
  flat, and it is a replacement tweak in a family with repeated sim kills.

---

## Literature surveyed, deliberately NOT proposed

- **PowerInfer-2** (phase-separated residency: compute-bound prefill wants all experts, memory-bound
  decode wants a small hot set) and oMLX's disaggregated prefill/decode pools
  (`reference/omlx/docs/heterogeneous-cluster.md:205,585-594`): both need a second placement of the
  weights → forbidden by the ≤10.7 GB rule and the standing "no second machine" rule.
- **oMLX bit-exact sorted prefill** (`reference/omlx/docs/MoE_Expert_Offload.md:247-263`): reordering
  experts within a prefill burst improves locality, but our combine order is fixed for arrival-time
  compute and re-ordering the weighted sum risks a bitwise change; needs a native fixed-order kernel
  that does not exist here. More L18 than L08.
- **MoE-Infinity / ExpertFlow / Fiddler / EdgeMoE / MoE-Lightning** (activation-locality segment
  prefetch, hot-expert residency): their exact cores reduce to the killed prefetch + protect-decode +
  hot-pin families (`FACTS.md:114-117`; P23). The qwen38 "elastic slots lent to prefill then re-taken
  for decode" path (`docs/how-it-works.md:196-198`) is our already-killed D23/D06 (`w0-F8d-b.md:12,29`,
  `72/tasks.md:17-19,34-37`).
