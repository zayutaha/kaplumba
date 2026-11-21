# L27 — Host overhead per cycle (planning, staging, ExpertStore bookkeeping) — stance: literature

## Bound first (so the gains below are read in context)
FACTS frame: `wall_cycle = G + B·(1−f)/R`, G = 32.73 ms fixed GPU+host, R = 4.84 GB/s, f = 0.301, BASE 168.2 ms/cycle, τ = 2.055, 12.19 tok/s
(`FACTS.md:128-145`, `FACTS.md:15`). At unchanged bytes the SSD term is ≈140 ms/cycle, so **even hiding ALL fixed time gives 14.7 tok/s** (`FACTS.md:138`). L27 touches only a slice of G, so no host-side idea can reach 24.4. All gains below are DERIVED from 12.19 tok/s ÷ (168.2 − saved_ms) × 168.2.

Local measured host facts I build on (no new numbers invented):
- One command graph/cycle, ~974 dispatches, ~48 host steps; 2.26 ms finalize→submit gap, 3.5 ms pickup+signal + 2.3 ms gap, partly hidden by Awake spin (`70-sixteen-at-10gb/ideas/LOG.md:307-308`).
- ~109 ms cycle @15 GB = ~40 ms GPU + ~68 ms host window, but only 0.43 ms route + 0.18 ms pre-staging + 0.16 ms post-staging are un-overlapped — "honest ceiling a few percent" (`.../LOG.md:149-150`; background finalize bookkeeping ceiling 2.1%, `:157`).
- The engine already captures a graph/cycle (`runtime/metal/CommandGraph.hpp:23-146`) and uses GPU-written **indirect threadgroups** (`MetalBackend.mm:1162-1201`) but encodes command buffers only on the host (`MetalBackend.mm:1337,1599-1745`) — no indirect command buffers (ICB) and no device-side enqueue.

---

### IDEA A — Device-side command encoding (Metal ICB / CUDA-graph device enqueue) to collapse host coordination steps
- lens / stance: L27 (host overhead) / literature.
- mechanism: Keep the single host submit per cycle, but move the *pure-coordination* host steps into a GPU-executed indirect command buffer. Targets: `CommandGraph.hpp:86-113` signal/wait/host/hostDeferred/resume, `ExpertStore.cpp:4237-4243` (prepareCandidatePrefetch/publishCandidatePrefetch), `KvHistoryStream.cpp:288` (finish), and the spin launches `MetalBackend.mm:1251-1257,1335-1347`. Keep the real `pread`/staging host steps (`QwenTarget.cpp:43,63,86,121,156`, `Qwen4ExpTarget.cpp:62,83,106,128`) on the CPU — ICB cannot issue file reads. Literature line: PagedAttention/vLLM (SOSP 2023) and SGLang (NeurIPS 2024) cut per-step CPU launch cost with CUDA-graph capture (already done here); the next step in that line — device-side enqueue / indirect command buffers, as in FlashInfer's graph-friendly kernels (MLSys 2025) and GPU-driven pipelines in Fiddler (USENIX ATC 2023) — is absent here.
- exact because: identical kernel set, identical order, identical buffer bindings and params; only the encoding site (host→GPU) changes. No arithmetic, routing, quantisation or sampling change.
- memory delta: ICB scratch ≲1 MB, taken from the non-Metal residual 0.35–0.40 GB (`FACTS.md:60`); net 0 growth, total ≤10.7 GB.
- gain arithmetic: collapsible coordination is the un-hidden 2.26 + 3.48 = 5.74 ms/cycle (`LOG.md:307-308`, MEASURED @15 GB) → 168.2 → 162.5 ms/cycle → **12.66 tok/s, +0.47** (DERIVED). Only half collapsible → +0.24. Ceiling even if every host step vanished is 14.7 tok/s (`FACTS.md:138`).
- dead-list check: closest is T16 "launch/dispatch fusion" KILL — realizable saving 0.041 ms/cycle vs 3 ms gate, 690.3 disp/cycle total (`70…/implementation_notes.md:56-57`, `workers/t16-launch-profile.md:3,7`); changed condition: T16 fused *GPU dense dispatches*, this targets *host coordination steps* (the 3.5 ms/step serialization, `LOG.md:17`). Also `SESSION-2026-11-15-insights.md:35` "dense dispatch fusion already fused" — same distinction. `LOG.md:320` rejected "merging draft/target submits"; this does not merge submits.
- cheapest offline test: source-only script that classifies each of the 48 host steps as pure-coordination vs touching `pread`/host staging; replay the CPU host-step timings in `cycles.jsonl` (`FACTS.md:107`) to sum collapsible ms. Sabotage: mark a `pread`-containing step collapsible and confirm the script flags it / changes the sum. No model load.
- confidence: low — gain is inside the ±0.2–1.0 tok/s cross-run spread (`FACTS.md:12`), and most host steps do real CPU work that ICB cannot absorb.

### IDEA B — GPU-side MTLSharedEvent wait for demand-read completion instead of host `finish()` (async offload pipeline)
- lens / stance: L27 (host overhead) / literature.
- mechanism: At `ExpertStore.cpp:2124,2172` the host waits for a demand expert read; encode `MTLSharedEvent` wait/signal in the command graph (`CommandGraph.hpp:89-91`) so the GPU blocks until the SSD completion handler signals, with a fixed combine order. This is the standard async expert pipeline of Fiddler (ATC 2023), MoE-Infinity (NSDI 2024), PowerInfer-2 (SOSP 2024) and the demand-paging runtime of LLM-in-a-flash (2024): overlap transfer completion with GPU work without a CPU round trip. Floated locally as `LOG.md:249-250` but never A/B-tested.
- exact because: events only order work; the same expert bytes are read and combined in the same order, same routing, same sampler. No speculative skipping.
- memory delta: 0 MB (one shared-event pair per lane, already present per `LOG.md:307-309`); total unchanged.
- gain arithmetic: DERIVED ceiling 3.5 ms/cycle = 3.2% (`LOG.md:249-250`) → 168.2 → 164.7 ms/cycle → **12.49 tok/s, +0.30** (DERIVED); requires the host wait to be on the critical path, which is unmeasured at 10.7 GB (no per-bucket ledger — `FACTS.md:48`).
- dead-list check: closest is "per-arrival expert compute" / "per-expert arrival gating" (`FACTS.md:117`, `LOG.md:17`), killed because it *added* a host step (~3.5 ms each). Changed condition: this *removes* one host step; it is the same measured 3.5 ms/cycle price in the opposite direction. `LOG.md:320` rejected shared-event reuse across commands — this uses one correctly paired event per lane, not reuse.
- cheapest offline test: replay `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`FACTS.md:149`) to count cycles where host wait is actually on the critical path (read finishes after GPU work is ready) vs already satisfied; sabotage with a trace where events signal before the wait and confirm zero predicted saving. No model load.
- confidence: med — strong literature precedent and a bounded 3.5 ms ceiling, but no 10.7 GB measurement that the wait is unhidden.

## Note on two literature lines I did not promote
- Baked static expert metadata (Klotski MICRO 2023 offline liveness; EdgeMoE MLSys 2023 in-memory index; LLM-in-a-flash static window table; PowerInfer-2 baked sparse metadata) would remove ExpertStore per-cycle bookkeeping, but the entire un-overlapped route + pre-stage + post-stage CPU work is 0.43 + 0.18 + 0.16 = 0.77 ms/cycle (`LOG.md:149-150`) → +0.06 tok/s. Below noise; do not spend a stage on it.
- A dependency-aware 2–4 thread host-step pool (literature: work-stealing / task runtime, cf. vLLM's async scheduler) has the largest local ceiling, 5.3% (`LOG.md:151-153`) → +0.65 tok/s → 12.8 tok/s. Still far short of 24.4 and it mutates store-touching step order (correctness risk). Mentioned for the integrator lens, not proposed here.

Stance summary: literature offers exact host-overhead removals, but at 10.7 GB their combined realistic headroom is ≈0.3–0.9 tok/s (12.5–13.1 tok/s). 2× must come from bytes/cycle and overlap (FACTS §Frame), not from L27.
