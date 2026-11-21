# L28 / integrator — CPU P-cores as a second compute engine for arriving experts

## Blocker first: what the shipped stack already does

The lens premise ("spare CPU can finish arriving experts") is **half false at 10.7 GB**:

- **There is no CPU expert matvec in the shipped tree.** Every routed gate/up/down is a Metal kernel
  (`runtime/ops/MoE.cpp:126-219,262-294`), and staging→arena is itself the GPU kernel `moe_expert_load`
  (`runtime/ops/MoE.cpp:708`); the CPU only does raw copies (P17, `70-sixteen-at-10gb/ideas/SIXTY_LOG.md:409-413`).
- **The read-wait window is already filled by GPU work.** `SPLASH_EXPERT_EXECUTION=overlap`
  (`~/.kaplumba/bin/splash-chat:26`) selects `ResidentSplitOverlap`
  (`runtime/model/ExpertStore.hpp:150`; `ExpertStore.cpp:4093-4117`): `graph.hostDeferred(...)` +
  `addRoutedResident(...)` + `graph.resume()` compute resident experts *while the misses load*.
  `SPLASH_LOOKAHEAD_PARTIAL=1` (`splash-chat:39`) even carries that resident-only output through the next
  layer's router and read-ahead (`runtime/model/ExpertLookahead.hpp:3-8`). A CPU arrival path is therefore a
  **third** engine competing with the GPU overlap path for the same window, not a free second one.
- **The P-cores already run the SSD readers** at `QOS_CLASS_USER_INTERACTIVE`
  (`runtime/model/SsdReaders.cpp:523`; shipped `SPLASH_SSD_READERS=8`, `SPLASH_AHEAD_READERS=6`,
  `splash-chat:31`). A matvec pool on the same cores competes with the 5.77 GB/s read rate that dominates
  wall time (FACTS:16,131). This is why D18/P17 were killed (`SIXTY_LOG.md:157-162,409-413`).

So L28 is viable **only** as: a low-QoS pool that computes *arriving misses*, the GPU dropping those experts'
main-pass MoE dispatches, with the arena repack still run so future hits survive. Pure FLOP replacement with
no overlap would be *slower* than the GPU — the entire value is hiding that compute under reads (frame `h`).

### IDEA 1 — CPU arrival matvec × ResidentSplitOverlap: collapse the post-last-byte MoE
- lens / stance: L28 × L18/L20 (per-arrival compute, cross-layer pipeline) × frame `h`; integrator — the
  multiplication is "GPU computes resident experts during the read, CPU computes the missing ones in the
  same read window, and the GPU's main-pass MoE dispatch for those misses disappears." Neither half works
  alone: GPU cannot start a miss before its bytes land; CPU after the last byte just replaces GPU time.
- mechanism: hook the completion of `ExpertStore::load` / `SsdReaders::Batch::end`
  (`ExpertStore.cpp:4014-4050,4093-4120`; `SsdReaders.cpp:33-40`). When a miss lands in staging, run a
  scalar/NEON dequant matvec for its quant format (IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS gate+up, Q2_0/IQ4_NL down —
  FACTS:68-69) on a low-QoS pool; write bf16 outputs into a combine buffer keyed `(cycle, block, row, rank)`.
  The decode graph skips those experts' tiles in the main MoE pass; `moe_expert_load` still fills the arena
  (2.59 ms/cycle @15 GB, FACTS:43). Fixed combine order = current tile order, so the reduction is identical.
  Crucially, add **zero** new GPU events/host steps — each extra host step costs ~3.5 ms/cycle
  (`70-sixteen-at-10gb/ideas/LOG.md:15-17`; `w0-F8c-a.md:64`).
- exact because: the CPU routine must reproduce the Metal `matmul2d` fp32 accumulation order and bf16 store
  bit-for-bit; no top-k, route, router weight or dequant-table change. This is a reference-implementation
  problem. Precedent: CPU SME fp32 was proven bitwise-equal to the GPU dense kernel (spec 58,
  `ane_prefill.md:219-220`), **not** yet for the quantized MoE dequant path — that is the new gate.
- memory delta: +~4 MB for 8 rows × 2560 × 2 B × 48 layers × 2 combine buffers (DERIVED from FACTS:66-67),
  carved from the 0.35–0.40 GB non-Metal residual (FACTS:60); total stays ≤10.7 GB. No arena bytes added.
- gain arithmetic (DERIVED/GUESS labelled): @15 GB the MoE bucket is 16.68 ms/cycle and repack 2.59 ms
  (FACTS:43); there is **no** 10.7 GB bucket ledger (FACTS:48), so applying it is a GUESS. Frame
  (FACTS:131-133): `wall = G + B(1−f)/R`, G=32.73 ms, B=971 MB/cycle, f=0.301, R=4.84 GB/s → read=140.3 ms,
  wall=173.0 ms vs measured 168.2 ms (frame overpredicts 2.8%). Removing all 16.68 ms of MoE: G′=16.05 →
  156.3 ms → **13.1 tok/s**; removing only the missing half (hit 52%, FACTS:14): G′=24.39 → 164.7 ms →
  **12.5 tok/s**. Subtracting the same delta from measured 168.2 ms gives 13.6 / 12.9 tok/s. So the band is
  **+7.9–11.3% (optimistic) or +2.4–5.4% (realistic, misses only)** against 12.19 — far below 24.4.
  CPU capacity is not the binding limit: 409 routed/token × τ 2.055 = 841 experts/cycle × 3×1,638,400 MAC×2
  = **8.27 GFLOP/cycle** (DERIVED); at the measured P-cluster 3.23 TFLOPS, 2 SME threads (`SIXTY_LOG.md:394-398`)
  that is 2.6 ms, and even at the whole E-cluster's 0.13–0.16 TFLOPS (`58/.../t19/cpumix2.log`, `spec58:179`;
  this is a cluster total, do **not** divide again per core) it is 52–64 ms — both fit the 140 ms read window.
  Dequant IQ overhead is unmeasured (GUESS). The gain is bounded by GPU time removed, not by CPU FLOPS.
- dead-list check: closest = idea 15 `cpu-experts-on-arrival` (`15-cpu-experts-on-arrival/spec.md:1-14`),
  OPEN/PARTIAL with gate ≤0.5 ms/expert/token and ≥+8% tg/s never measured (`w0-F8a-a.md:21`,
  `w0-F8a-b.md:20`); also P15/P16/P17 (`SIXTY_LOG.md:394-413`) and per-expert arrival gating KILL
  (≤+0.6 tok/s, host-step overhead; `69/research-agents/implementation_notes.md:5-9`, `w0-F8e-b.md:32`).
  **Changed condition with numbers:** P15/P16/D18 were measured on 15 GB *prefill* where both SME units were
  busy; here the CPU is idle during ~140 ms of reads/cycle (FACTS:131,140), so capacity is free — but P17's
  "readers already P-core, repack is a GPU kernel" still holds, so use a low-QoS scalar/NEON path and do not
  assume 3.23 TFLOPS. Note spec-15's ≤0.5 ms/expert gate is only meaningful for the *straggler subset*: applied
  to all 409 routed/token it is 204.5 ms/token > today's 81.85 ms/token (DERIVED) and trivially fails.
- cheapest offline test: stream a few experts from `~/.kaplumba/models/splash-iq3-packed/experts.bin`
  (51.15 GB, FACTS:70) plus one cycle's misses from `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl`;
  microbench the dequant matvec at M=8,K=2560,N=640, sum over the trace's miss set, and bit-compare outputs
  against a saved GPU dump. Kill if >0.5 ms/expert/token (spec-15 gate), if any output bit differs, if any
  new host step appears, or if projected ms/cycle ≥ the GPU MoE time removed.
- confidence: **med-low**. Mechanism and CPU capacity are plausible; the honest win is +2–8%, it needs a
  bit-exact reimplementation of six quant formats, and it needs the GPU to actually drop dispatches it owns.

### IDEA 2 — CPU matvec × cache-aware wider verify (L28 × L12/L14 × L10): buy τ with spare compute, not bytes
- lens / stance: L28 × L12/L14 (cache-aware proposal / width from cache state) × L10 — this is the pair that
  **multiplies**: wider verify raises τ, CPU offload absorbs the extra MoE compute, and cache-aware q keeps the
  expert union (the dominant extra cost) from growing. Either half alone loses.
- mechanism: with Idea-1's arrival pool active, raise the adaptive sampled row cap only when the added rows'
  expert union is mostly resident (use `routes.jsonl` sibling-union counts + the logistic acceptance model,
  `VerifyBudget.hpp:77`). Extra rows' MoE runs on the CPU pool; GPU keeps the retained row. Fixed combine
  order over rows is unchanged; sampling stays `u·q < p` with residual resampling (FACTS:77-79) on the
  **original** q — residency changes only the width decision, never q or p (L12's exactness caveat).
- exact because: any number of verified rows is exact under the existing acceptance rule; width from cache
  state changes work, not probabilities. CPU outputs still need Idea-1's bit-identity gate.
- memory delta: 0 beyond Idea-1's ~4 MB; wider rows reuse the existing 8-row scratch (FACTS:73-75).
- gain arithmetic (DERIVED): @15 GB prod 2.28 rows → τ 1.93, 112 ms, 14.63 tok/s; all-rows 7.97 → τ 2.38,
  237 ms, 9.02 tok/s (FACTS:28-29). Extra MoE compute ≈2–3×16.68 = +17–33 ms/cycle (GUESS); offloading it
  alone → 204–220 ms → 10.8–11.7 tok/s, **still worse than prod** — bytes, not compute, are binding. Only if
  L12 keeps union bytes flat does the τ gain convert: τ′=2.055×(2.38/1.93)=2.534 → 2.534/0.1682 = 15.1 tok/s
  @10.7 GB; with h=1 (140.3 ms) → 18.1 tok/s (all DERIVED). Ceiling still <24.4; a bytes cut is also needed.
- dead-list check: closest = wider/all-rows verify KILL (`w0-F8b-b.md:24`, `w0-F8b-a.md:25`; FACTS:28-29)
  and 70 "cost-min width" KILL at 1.55% (`w0-F8c-c.md:63`); P16 whole-layer CPU KILL (`SIXTY_LOG.md:401-408`).
  Changed condition: those sweeps ran with MoE compute on the GPU and bytes growing; this survives only if
  `routes.jsonl` shows added rows' union bytes ≈ flat **and** CPU bit-exactness passes. If either fails, it is
  the same kill — drop it.
- cheapest offline test: on `routes.jsonl`, compute the expert union and miss bytes for 8 active rows vs
  2–4 rows per cycle; feed bytes + τ′ into `model/speed_model.py`. Separately run Idea-1's CPU microbench.
  Kill if union bytes rise >5% or predicted gain < live spread (±0.2–1.0 tok/s, FACTS:12).
- confidence: **low**. Depends on an unproven flat-union result, CPU bit-exactness, and leaves ≥6 tok/s to
  other levers even if both hold.

## Coordinator takeaway
L28 is an **enabler, not a 2× lever**. Standalone it removes at most the post-read part of a 16.68 ms/cycle
MoE bucket that exists only in a 15 GB ledger → ~12.5–13.6 tok/s (+2–11%). Its real value is the *pairing*:
CPU arrival compute × GPU resident-split overlap × (if proven) flat-byte wider verify, with a stacked ceiling
~18 tok/s (DERIVED). Every path to 24.4 still needs the bytes/token cut that L28 cannot supply (FACTS:33-38,
144-147). Rank below the byte-cutting levers; keep flag-gated and default-off, and kill it at the offline
bit-identity + ms/expert gates before any live run.
