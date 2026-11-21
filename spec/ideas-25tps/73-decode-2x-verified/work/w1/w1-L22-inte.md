# w1-L22-inte — L22 (GPU-side event waits, command buffer, host sync), stance `integrator`

Read: WORKER-RULES, LENSES, FACTS, spec.md, splash-chat:25-45, ExpertExecution.hpp,
CommandGraph.hpp, MetalBackend.hpp:214-309 & mm:1600-1810, Runtime.cpp:3180-3399 & 4031-4160,
ExpertStore.cpp:3306-3480 & 4060-4140, QwenTarget.cpp:782-870, Qwen4ExpTarget.cpp:626-757,
MoE.cpp:390-425, w1-L22-lite, w1-L20-inte, w1-L18-arch, w0-F8c-b/c, w0-F8e-a, h2-host-gpu.md,
BASE_1/result.json. No model run, no build, no edit outside this file.

## Integrator finding first — the multiplying pair, and what the shipped stack blocks

**Pair:** L22 owns `h` (the share of fixed GPU+host work `G` hidden under SSD reads,
`model/frame.py:7`). It multiplies only with a **byte lever** (L01/L02/L04/L09), never with
another overlap lever. Reason: `h` is inert while I/O dominates — at BASE `B(1−f)/R ≈ 140
ms/cycle ≫ G = 32.73 ms/cycle`, so even `h=1` is just 14.7 tok/s (FACTS.md:131-133,137); `h`
enters the active `max` term only once bytes fall to `x ≲ 284 MB/token` (w1-L20-inte:
14-16, DERIVED via frame.py). The complete stack `h=1 + R=6.69 − 12.4% wasted prefetch`
reaches only 23.1 tok/s (FACTS.md:142). So **L22 is a post-byte-cut multiplier with a hard
14.7 tok/s solo ceiling** — it cannot be the 2x path, and it must be sequenced after a proven
byte cut.

**What today's shipped stack does that blocks L22 (all checked in source):**
1. `SPLASH_EXPERT_EXECUTION=overlap` already ships (`splash-chat:26` → `ResidentSplitOverlap`,
   `ExpertExecution.hpp:36-53`), so "enable overlap" is dead; it measures ≈full
   (11.330 vs 11.331 tok/s, `splash-overlap-expert-wait/implementation_notes.md:51`).
2. The awake spin (`HostStepGpu::Awake`, default `SPLASH_EXPERT_DECODE_HOST_STEP_GPU=awake`,
   `ExpertExecution.hpp:18-21`; spin = `host_step_wait`, `MetalBackend.mm:1332-1347`) is a
   deliberate clock-preservation mechanism, and removing it is arithmetic ~0 ms
   (h2-host-gpu.md:74-75; w1-L18-arch.md:119). It is not a free win.
3. One `CommandGraph` per cycle with **48 ordered per-layer host steps** (`Runtime.cpp:4127-4157`;
   `ExpertStore.cpp:4092-4128`, one `addLoad` per layer via `MoE.cpp:409`), executed on a
   **single-threaded host runner** (`MetalBackend.hpp:243-245`). Every host step is a GPU
   stall/spin boundary (pickup+signal 3.48 + submit gap 2.28 = 5.76 ms/cycle MEASURED,
   w0-F8e-a.md:40; FACTS.md:47). Fusing 48→1 is already KILL at ≤4.7% (w0-F8c-b.md:74,
   w0-F8c-c.md:57).
4. The exact dependency chain: layer l+1's router needs l's exact MoE output, available only
   after `finish(demand)` + repack; the provisional lookahead output is rewritten before the
   exact pass reads it (`ExpertLookahead.hpp:6-8`, `Qwen4ExpTarget.cpp:708-710`). So no real
   cross-layer work can enter l's window.

**Measured envelope at 10.7 GB (BASE_1/result.json, summed `status_delta` over 4 turns):**
`total_gpu_ms=112,523`, `total_wall_ms=112,714`, `total_host_wait_ms=77,459`,
`total_host_spin_gpu_ms=106,818`, host-step `work_ms.total=73,207` over 32,160 samples,
1377 tokens / 670 cycles → **167.9 gpu ms/cycle, 115.6 host-wait ms/cycle, 159.4 spin
ms/cycle, 48 host steps/cycle × 2.28 ms = 109.3 ms/cycle of host-step work** (all DERIVED
from the cited file). This confirms h is small: the GPU already spends ~95% of decode wall
in spin, and the ~43.8 ms/cycle "spin beyond window" is real layer compute (h2-host-gpu.md
Open measurement), i.e. there is little GPU time left outside read windows to hide.

---

### IDEA 1 — Sequence byte-cuts before L22 work; fund the deferred window once, not three times
- lens / stance: L22 × A (L01/L02/L04/L09 bytes-per-miss) and C/D (L18/L20 window tenants), integrator (ordering + non-additivity result).
- mechanism: A PLAN-2X stage rule, not an engine change. Freeze the shipped sync stack (`SPLASH_EXPERT_EXECUTION=overlap`, `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` splash-chat:26,32). Do not fund any command-buffer/one-CB/spin-removal stage (all killed, §blocks 1-3). Require a byte lever to prove `x ≲ 284 MB/token` offline first; only then re-price the single shared `hostDeferred` window (`CommandGraph.hpp:106-113`, `ExpertStore.cpp:4093-4117`). Its candidate tenants — resident gate/up (shipped), missing-tile tail (L18 ~8.0 ms), pre-read plan (D1 ~10.8 ms), shared expert (~2 ms) — consume the **same** ~140 ms read window and **the same** `MoeScratch` (`MoE.hpp:200-219`), so their gains are bounded by the window length, NOT by the sum of their standalone ms. Cap `h` at `max(tenant_i) + small`, not `Σ tenant_i`.
- exact because: no engine change is proposed here; the frozen flags are the shipped, identity-tested stack (FACTS.md:73-80). Correctness cannot regress.
- memory delta: 0 MB.
- gain arithmetic: frame.py, FACTS.md:131-145 (DERIVED): at BASE `x=472.6`, `h=0→11.88`, `h=0.16→~12.2` (inside the 12.19±spread), `h=1→14.7`; at Belady `x=253.8`, `h=0→19.02`, `h=0.16→~19.5`, `h=1→~21`; `h=1+R=6.69−12.4%→23.1`. `x_needed@24.4` = 174 (h=0) → 191 (h=0.16) → 392 (h=1,R=6.69). L22 relaxes the byte requirement by only 4–10% and cannot substitute for a byte cut.
- dead-list check: closest are the re-tunes already killed — one-CB 61 T1b ~1.5 ms/cycle PARKED (w1-L22-lite.md:59-64), host fusion 48→1 ≤4.7%, dispatch fusion 0.041 ms/cycle (FACTS.md:119), spin removal ~0 ms. This idea re-proposes none; it only orders stages and states a non-additivity constraint the existing reports assume away when they sum tenants (w1-L20-inte.md:29-31 sums 3.2+2.0+0.18; w1-L18-arch.md:93 sums 8.0+10.78).
- cheapest offline test: run `model/frame.py` at (x,h) = (472.6,0), (472.6,0.16), (253.8,0), (253.8,0.16), (253.8,1); show 11.88/~12.2/19.02/~19.5/~21 and x_needed 174/191/392. Sabotage: set h=0 and confirm the ordering gate flips (byte cut now strictly required).
- confidence: high — follows algebraically from the coordinator-calibrated frame model and the consolidated dead list; makes no new speed claim.

### IDEA 2 — Price `h` and SSD busy% offline from the saved cycle logs before any L22 stage is funded
- lens / stance: L22 × F (frame/bounds), integrator (measurement enabler for the largest lever family).
- mechanism: FACTS.md:128-133 admits `h` is NOT calibrated and :148-149 says SSD busy% at 10.7 GB is NOT measured, yet both are the basis of every `h`-based forecast in W1. The data to bound them is already on disk: `cycles.jsonl` fields `command_wall_ns`, `gpu_command_span_ns`, `host_wait_ns`, `host_spin_gpu_ns` (w0-F9-a.md:24, w0-F9-c.md:47; `splash-exactness-recheck/evidence/{T,auto}/cycles.jsonl`) and the 10.7 GB `BASE_1/result.json` totals cited above. Offline script: per cycle compute `real_gpu = gpu_span − host_wait`, `spin_beyond_window = host_spin − host_wait`, `read_window = host_wait`; report medians and the ratio `real_gpu / (real_gpu + read_window)` as an upper bound on hideable fixed time. No model, no build.
- exact because: pure measurement; nothing is changed in the engine or the outputs.
- memory delta: 0 MB.
- gain arithmetic: no speed claim. Value is decision-theoretic: w1-L20-inte.md:31 used `h_real≈0.164` and w1-L18-arch.md:23 used 8.0 ms/cycle from a 15 GB op-timer proxy — both are GUESS-grade until this measurement exists (h2-host-gpu.md "Open measurement: these cannot all hold"). Replacing a GUESS with a MEASURED `h` changes the byte-cut target that the whole PLAN must hit (174 vs 392 MB/token is a 2.3× spread).
- dead-list check: not a re-proposal. Spec 61 T1b's timing proxy was withdrawn for lack of a method (w1-L22-lite.md:59-61); this supplies a partial one from existing fields, with the honest limitation that no per-layer timeline exists, so it bounds rather than proves `h`.
- cheapest offline test: the script itself is the test; sabotage by adding a constant to `host_spin_gpu_ns` and confirming the derived bound moves in the expected direction. Gate: if measured hideable fixed time < 4 ms/cycle, kill all L22 stages (spec 61's own gate).
- confidence: high on feasibility, med on precision (no per-layer timeline; spin has a head start, MetalBackend.mm:1399, so `host_spin` over-counts).

### IDEA 3 — Reuse the already-committed deferred slot for the missing-tail tiles (L22 × L18), counted once
- lens / stance: L22 (command-buffer/host-sync structure) × L18 (per-arrival compute), integrator; the one concrete engine mechanism with a changed condition.
- mechanism: in `ExpertStore::addLoad` the shipped `hostDeferred`/`resume()` pair already runs `addRoutedResident` + the lookahead chain while the host issues/waits for demand reads (`ExpertStore.cpp:4093-4117`; `Qwen4ExpTarget.cpp:649-656`). The missing-tile down tail and the pre-read route/job plan still run after `resume()` (`MoE.cpp:411`; `ExpertStore.cpp:3306-3405`). Add a flag-gated path that dispatches those tiles into the **existing** deferred interval on the `staged` tile (`splash-chat:27`) only, grouped 2–4 completions per layer (not one per expert — the D2 killer was an extra host step per expert, ~3.5 ms each, w0-F8c-b.md:12). Keep combine's fixed slot/route order (`MoE.cpp:143-174,275-303`) and add ≤1 host step per layer. Do not also claim D1's 10.8 ms in the same interval — this is Idea 1's non-additivity rule applied concretely.
- exact because: gate/up writes each expert's own staging slot; `moe_combine` sums in fixed `routeRows`/`routingWeights` order (`MoE.cpp:611-615`); only dispatch position changes, same kernels, inputs, quantisation and sampling. Bit-identical output (same guarantee the shipped lookahead relies on).
- memory delta: 0 MB net — reuses `MoeScratch.tileDescriptors`/`tileCount` (`MoE.hpp:200-219`) and existing arena/staging slots; a few KB of counters. Total stays ≤10.7 GB.
- gain arithmetic: missing fraction 1−0.52 = 0.48 (FACTS.md:14) × MoE op-timer 16.68 ms/cycle (FACTS.md:43, a 15 GB proxy → GUESS) = 8.0 ms/cycle hideable [DERIVED, w1-L18-arch.md:23]. Cycle 168.2 → 160.2 ms → **12.83 tok/s, +5.2%** at BASE (DERIVED); at Belady x=253.8 with the same 8.0 ms hidden, frame.py gives ~19.9 vs 19.0 (+5%). Hard gate from source: gain/layer = min(gate/up time of early-landed experts, arrival spread) — if median spread <0.5 ms the idea dies (h2-host-gpu.md:54-57). Cannot reach 24.4.
- dead-list check: closest is "67/70 per-arrival compute" KILL (w0-F8c-b.md:12, w0-F8c-a.md:98; FACTS.md:117) at 18.6% miss / 3.2 ms tail on a 123 ms @15 GB cycle, with a per-expert host-step tax. Changed condition with numbers: 18.6%→48% miss and 33–66 ms→~140 ms read window (FACTS.md:14; w1-L18-arch.md:61-62), so the tail is 8.0 ms, ~2.5× the old world; plus this design reuses the shipped per-layer deferred slot (≤1 extra host step, not one per expert). Not `SPLASH_PACKED_MERGE` (bytes unchanged); not deeper lookahead (depth stays 1).
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` (FACTS.md:101-103) — per cycle×layer count `inverse==kNoSlot` routes and the 8-row spread; multiply missing-tile count by 16.68 ms / tiles-per-layer to test the 8.0 ms bound. Arrival spread is NOT FOUND offline (needs `SPLASH_EXPERT_SLOT_TRACE` read_start/finish, ExpertStore.cpp:100); kill if <0.5 ms. Sabotage: force the new dispatch after `resume()` and confirm the trace-derived gain vanishes.
- confidence: low-med — exactness and arithmetic are sound with a quantified changed condition, but the decisive arrival-spread number is not on disk, the 16.68 ms is a 15 GB proxy, and ~5% is a stackable stage only, never a 2x path.
