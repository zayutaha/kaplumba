# w1-L22-lite — lens L22 (GPU-side event waits, command buffer, host sync), stance literature

## Envelope first
Literature's headline trick for this lens (persistent command buffer / CUDA-graph replay plus reader-signalled
events) buys **overlap `h`**, and FACTS caps that lever: `h=1` alone is **14.7 tok/s**, i.e. +20.6% over 12.19,
not 24.4 (`FACTS.md:131-138`). Even perfect hiding of all 32.73 ms/cycle fixed GPU+host work (`FACTS.md:131-133`)
leaves a 20% ceiling; 2x needs SSD rate, page-cache fraction and bytes/token to move too (`FACTS.md:144-147`).
Measurements here are far below that ceiling: shipped overlap ≈0% (`spec/splash-overlap-expert-wait/implementation_notes.md:50-51`),
GPU-side headroom 2.7-4.2% (`…:53-59`), host sync (pickup+signal 3.48 + gap 2.28 = 5.76 ms/cycle) is the
"whole prize" at 5.3% of a 109 ms cycle (`spec/splash-gpu-step-diet/implementation_notes.md:37-38`). So L22 is a
small stackable lever, never a 2x lever.

Survey of the exact methods (no web): FlexGen zig-zag I/O/compute pipelining (Sheng et al. 2023), LLM-in-a-Flash
windowed weight streaming (Almaraz et al. 2024), PowerInfer-2 pipelined CPU/GPU tensor partitions (2024), Fiddler
expert prefetch + co-execution (Yu et al., ICML 2023), CUDA Graphs / Metal `MTLSharedEvent` persistent replay, and
warp-specialised async-copy overlap (FlashAttention-3/CUTLASS 2024). Every one is either **already present** here
(EARLY_AHEAD, demand-first, resident-in-window, overlap execution: `spec/splash-ssd-fill-gaps/implementation_notes.md:9-12`,
`FACTS.md:10`) or was tried and killed (records below). Two ideas follow; only the first has a changed condition
worth reopening.

### IDEA 1 — Per-expert arrival gating with GPU-visible ready flags (Fiddler / PowerInfer-2 fine-grained dependency)
- lens / stance: L22 / literature (Fiddler CPU-GPU co-execution; PowerInfer-2 pipelined tensor blocks).
- mechanism: replace the batch-level `readers->finish(*demand)` (`runtime/model/ExpertStore.cpp:1944`) with one
  GPU-visible ready bit per arena slot, set when that slot's read lands; the resident/combine command segment waits
  per slot instead of per layer. Gate/up of expert *i* runs as slot *i* becomes ready; down accumulates only after
  its own routes are ready, into the **fixed** combine order. No extra host step per expert (the killer in D2):
  host enqueues once, GPU polls flags. Fixed-order sum preserved.
- exact because: each expert writes its own slot (owner check `ExpertStore.cpp:1265`); gate/up and down are exact
  per-expert computations, combine order and summation unchanged; no routing, weight, quantisation or sampling
  change. Bitwise-identical output.
- memory delta: 0 MB (a few KB of ready flags in existing scratch) — total stays ≤10.7 GB.
- gain arithmetic: @15 GB missing-tile MoE tail = 18.6% × 17.35 = 3.2 ms/cycle (`spec/splash-overlap-expert-wait/implementation_notes.md:39,48`).
  At 10.7 GB hit is 52.0% (`FACTS.md:14`) vs 81.4% resident there (`…:47`), so missing share 48% → tail ≈ 17.35×0.48
  = **8.3 ms/cycle** (DERIVED). Cycle 168.2 ms (`FACTS.md:15`) → 159.9 ms → τ 2.055/0.1599 = **12.85 tok/s, +5.4%**
  (DERIVED). Hard cap: entire fixed GPU+host G = 32.73 ms/cycle (`FACTS.md:131`), so ≤ 19.5% cannot be exceeded;
  realistic share ≤8.3 ms. Far short of 24.4.
- dead-list check: closest is D2 per-expert arrival gating, KILL at ≤3.2 ms / +2.7% (`spec/splash-overlap-expert-wait/implementation_notes.md:54-56,68-69`);
  D3 shared slices ≤2 ms KILL (`…:55,70`). Changed condition with numbers: hit 81.4% → 52.0% (`FACTS.md:14`; `…:47`),
  missing tail 3.2 → 8.3 ms, so the same mechanism now sits at ~4.9% of the longer 168 ms cycle — just at the 5%
  gate instead of well under it. The old kill also assumed a host step per expert (pickup+signal 1.8+1.7 ms each,
  `…:69`); GPU-side flags remove that tax, which is the specific design change.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` + `SPLASH_EXPERT_SLOT_TRACE` read start/finish events
  (`ExpertStore.cpp:100`) to build per-slot readiness timelines; compute the critical path of gate/up→down→combine
  under batch-wait vs per-slot-wait. If path shortening <4 ms/cycle on the trace, kill without a model.
- confidence: low-med — hit-rate change is real and quantified, but the host-step tax that killed D2 may reappear,
  and 12.85 tok/s is nowhere near the target; stackable only.

### IDEA 2 — Persistent one-CB decode graph with pre-read host planning (CUDA Graph / 61 + 60 Idea 3) — recommend NO
- lens / stance: L22 / literature (CUDA Graphs replay, FlexGen zig-zag block scheduling).
- mechanism: one long-lived command buffer per cycle with `MTLSharedEvent` waits on read completion, and move the
  next step's read-plan build (`ExpertStore.cpp:1866-1886`, done with no read in flight per `…:23`) into the current
  read window; drop the 48-49 per-layer host submit/pickup/signal boundaries.
- exact because: same kernels, buffers and order; host bookkeeping reordered only.
- memory delta: 0 MB planned (a few MB of extra in-flight command state is a GUESS and would violate the memory gate).
- gain arithmetic: host sync 5.76 ms/cycle MEASURED (`spec/splash-gpu-step-diet/implementation_notes.md:37-38`),
  D1 ceiling 10.8 ms/cycle (`spec/ideas-25tps/60-decode-speed-freebuff/ideas.md:98-112`) → 16.6 ms ceiling →
  151.6 ms → 13.56 tok/s (+11%, DERIVED, and likely far less since the parts overlap already). The absolute
  envelope is `h=1` = 14.7 tok/s (`FACTS.md:137`). Cannot reach 24.4.
- dead-list check: 61 T1b correct (0 stale reads / 100,032 boundaries) but ~1.5 ms/cycle (~1%), timing proxy
  withdrawn, PARKED, reopen only with ≥4 ms/cycle (`spec/ideas-25tps/61-decode-one-command-buffer/tasks.md:9-16`);
  70 persistent kernel + reader events +3-5% ceiling (`spec/ideas-25tps/70-sixteen-at-10gb/ideas/EXTREME_LOG.md:44-45`);
  early spec submit −0.5% (39, `FACTS.md:115`); dispatch fusion 0.041 ms/cycle (`FACTS.md:119`). Changed condition:
  at 10.7 GB the cycle is longer (168 vs 109-123 ms), so the same 5.76 ms is a *smaller* share (3.4% vs 5.3%) —
  the kill gets stronger, not weaker. Only the never-tested D1 piece survives.
- cheapest offline test: none purely offline — D1's host-plan split needs a timed build (`…:66-67`); do not spend a
  live GPU run on the CB rewrite until a per-boundary timing method shows ≥4 ms/cycle (61's own gate).
- confidence: low — same mechanism killed twice; changed condition weakens it; maximum envelope +20% ≠ 2x.
