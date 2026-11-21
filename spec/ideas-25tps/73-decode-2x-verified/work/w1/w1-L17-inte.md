# w1-L17-inte — L17 (SSD idle-gap anatomy) × integrator stance

## Anatomy first (the fact that constrains every idea here)
The idle gap is NOT in the demand waits. On the shipped stack the device is 99.7% idle-free
inside demand waits (4.26 GB/s = its ceiling) and idle ~22% of the cycle (~24 ms) **during GPU
compute between layers, when no read is wanted** — the predicted reads are already done, so more
prefetch is only waste (`spec/splash-ssd-fill-gaps/implementation_notes.md:21,23,48`). The queue
drains between layers, not during waits (`:25`); demand shares the saturated device with 32%
speculative bytes during waits (`:26`). So the two engines alternate rather than overlap:
`[SSD busy / GPU waiting on host pread] [GPU kernels / SSD idle]`. That alternation *is* the
frame's `o≈0`, and `h` (hide fixed work under SSD reads) is the lever it creates (FACTS.md:131-133).
The cheapest direct measure of the gap at 10.7 GB is the already-shipped
`SPLASH_EXPERT_SLOT_TRACE` `read_start`/`read_finish` events (`ExpertStore.cpp:1882,1931`);
**SSD busy % at 10.7 GB is still NOT MEASURED** (FACTS.md:148-149). All three ideas below are
gated on that measurement.

Shipped stack blocks this lens in one specific way: it is a **single per-cycle Metal command**
("the engine runs one command at a time", `Qwen4Steps.cpp:488-492`), so no GPU/host fixed work
can execute in the demand-wait window even though the window is there.

---

### IDEA A — "Alternate the engines": fold ALL movable fixed work into the 100%-busy demand-read window
- lens / stance: L17 × integrator (combines L17 with 60-Idea-3/4/5, L22, L24)
- mechanism: Split the single command graph so the movable fixed work runs while the host blocks
  on `pread`, not after it. (1) Build the next step's read plan/group/piece lists
  (`ExpertStore.cpp:1714,1741,2092-2148`) during the current step's in-flight batch — 60-Idea-3,
  `60-decode-speed-freebuff/ideas.md:98-112`. (2) Run the DFlash drafter (~5.5–7 ms, GUESS,
  FACTS.md:48) in that window instead of inside the verify command. (3) Fold finalize→submit
  (2.28 ms) and pickup+signal (3.48 ms) into it with GPU-side `MTLSharedEvent` waits
  (60-Idea-4/5, `ideas.md:114-125`; NQ5b never measured). Keep `LOOKAHEAD_PARTIAL`/`REUSE_DOWN`
  and `EARLY_AHEAD` as-is — they already fill the *other* half (SSD during GPU compute).
- exact because: identical reads into identical spans, identical job tables, identical kernels in
  identical order, identical q and verify rule. Only the *placement* of host/drafter work changes.
  Greedy tokens and the sampling distribution cannot move.
- memory delta: 0 MB (reorders existing work; no new buffer, no new cache).
- gain arithmetic: G = 32.73 ms/cycle (FACTS.md:131). Movable fixed work ≈ 10.78 (host staging)
  + ~6 (drafter) + 5.76 (gap+pickup/signal) ≈ 22.5 ms → h ≈ 0.69 (GUESS, config mismatch: these
  components were measured @15 GB in `29-cycle-reconcile/evidence/reconcile.md:15-20`). Frame
  interp h=0→12.19, h=1→14.7 (`FACTS.md:137-139`): +0.69×2.51 ≈ **+1.7 tok/s → ~13.9** (DERIVED).
  This is a *multiply*, not an add: h=1 + R6.69 = 20.3, h=1 + R6.69 − 12.4% = 23.1
  (FACTS.md:140-142). h alone cannot reach 24.4 — it must be combined with R and bytes.
- dead-list check: closest is R12/spec-12 "drafter-critical-path DONE" (`README.md:16`), which
  only measured the 2.2 ms CPU tail and noted drafting runs inside the GPU window; it never
  tested running fixed work *during the host demand-wait*, which is the h lever. Also 39/36
  moved **read submission**, not host/GPU work (`w0-F8a-a.md:99`, `w0-F8c-a.md:51`). Changed
  condition: at 10.7 GB the wait window is ~1.4× longer (BASE 168.2 ms/cycle vs reconcile
  123.4 ms; FACTS.md:15), so there is more idle window to hide into. 60-Idea-3 was never killed
  (`w0-F8b-a.md:37`).
- cheapest offline test: from `29-cycle-reconcile/evidence/cycles-run-b.tsv` compute the per-cycle
  `rd_read_ms` preamble and check it exceeds 22.5 ms of movable work (lower bound @15 GB);
  source-audit `stage()`/`completeStaged()` to bound the truly movable fraction. At 10.7 GB no
  per-command trace exists (NOT FOUND) — needs implementation-phase `SPLASH_READ_TRACE`.
- confidence: **med** — exactness is trivial and the window is proven to exist; risk is whether
  a host `pread` wait can coexist with a submitted Metal command (single-command invariant).

---

### IDEA B — "Retarget, do not grow, the page cache" to raise f against the D30 null
- lens / stance: L17 × integrator (L17 × L01/L21 × f)
- mechanism: `SPLASH_EXPERT_READ_CACHE=1` + `SELECTIVE_CACHE unbounded` routes reads through a
  cacheable fd and yields Cached Files ≈3.7–3.9 GB and f = 0.301 (FACTS.md:10,17,131). 80.78 GB
  (12.4% of all reads) is unused prefetch (FACTS.md:13). Re-score speculative reads by *whether
  the predicted route becomes demand within the page-cache residency window*, using the
  `shadow_prediction` accuracy already logged by the slot trace (`ExpertStore.cpp:137-171`), and
  keep the cache byte budget fixed (Cached Files must not rise — FACTS.md:32).
- exact because: prefetch only. Demand reads, routes, quant formats and verify are untouched.
- memory delta: 0 MB; Cached Files held flat (re-target the same ~3.8 GB, never enlarge it).
- gain arithmetic: cutting the 12.4% unused bytes is the frame's "−12.4%" lever → **13.2 tok/s**
  (FACTS.md:141, +1.0). The larger prize is f: FACTS.md:144 says at h=1, R6.69, **f=0.45**, only
  ≤499 MB/token is needed — BASE is 472.6 MB/token (FACTS.md:14), so h + R6.69 + f0.45 reaches
  24.4 with **no byte cut at all** (DERIVED). At f=0.30 the requirement is ≤392 MB/token; BASE
  ×0.876 (the −12.4%) = 414 > 392, so bytes-only is insufficient and f must also rise (~0.33
  minimum, GUESS). This is the lever family FACTS.md:146-147 names.
- dead-list check: closest is 72 **D30** — hit +5 pp, reads −10%, yet tok/s flat (9.095 vs 9.055)
  (`w0-F8d-a.md:34`, `w0-F8d-b.md:36`). FACTS.md:24-25 explains the null: D30's custom binary
  **lacks READ_CACHE (f=0)**, while the shipped 10.7 GB config has it. Changed condition: run on
  the shipped READ_CACHE=1 stack and measure **f / physical bytes**, not hit rate. Also 38 logistic
  scorer was flat (`w0-F8a-a.md:98`) — it raised precision but never measured f.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` through the shipped LRFU at 2362
  slots plus the logged lookahead predictions; count speculative→demand hits at a *fixed* cache
  byte budget, current vs re-scored. Sabotage by shuffling prediction scores — the gain must vanish.
- confidence: **low-med** — D30 is a real warning; the changed-condition argument is grounded, but
  whether f can move without growing Cached Files is unproven.

---

### IDEA C — Spend the GPU-compute / SSD-idle 22% window on a second exact worker
- lens / stance: L17 × integrator (L17 × L28/L15 × L18)
- mechanism: the ~24 ms/cycle SSD-idle window between layers (`:23,48`) cannot take more prefetch.
  Use it instead for CPU P-core work that is currently on the critical path after reads —
  e.g. bit-exact, fixed-order integer matvec of already-resident experts (L28/L15) — so the GPU
  MoE portion of G is shorter when demand reads land. Fixed combine order preserved.
- exact because: only if the CPU integer accumulation order is made bit-identical to the GPU's;
  **this is the main kill risk** — a different accumulation order would change tokens.
- memory delta: 0 MB (no new buffers; uses existing resident expert tiles).
- gain arithmetic: if it removes even a third of the 41.03 ms GPU-kernel row @15 GB
  (`reconcile.md:17`) from the critical path, G falls ~13.7 ms → h-like +~0.9 tok/s (DERIVED,
  GUESS on movable share). Multiplies with A and B but is the smallest lever.
- dead-list check: closest are D2 per-expert arrival gating (≤3.2%, `<5%` gate) and
  "overlap-expert-wait" (~0%, `w0-F8e-b.md:32`); 15 cpu-experts-on-arrival is still OPEN and needs
  a CPU matvec bench (`README.md:14`, `w0-F8d-b.md:18`). Changed condition: those were measured
  @15 GB; the 10.7 GB SSD-idle window is longer, but no 10.7 GB number exists (NOT FOUND).
- cheapest offline test: microbench fixed-order integer matvec of one resident IQ3_S expert on a
  P-core vs the GPU kernel; verify bit-identical output, then compare its ms to the 0.5 ms
  inter-wait gap (`:23`) — if slower than the gap, KILL without a model run.
- confidence: **low** — exactness accumulation order and the tiny per-layer window both likely kill it.

## Bottom line (integrator)
The frame already contains the winning combination: `h=1 + R6.69 − 12.4% = 23.1` tok/s
(FACTS.md:142). reaching 24.4 needs **f** as well: at h=1/R6.69/f0.45, BASE's 472.6 MB/token is
already enough (FACTS.md:144). Idea A supplies h, Idea B supplies f and the byte cut, Idea C is
optional. The shipped single-command structure is the one thing that blocks A; the D30 null is
the one thing that could block B, and its cause (missing READ_CACHE in D30's binary) is now known.
Every one of these must be gated on the 10.7 GB SSD busy % from the slot trace before any live test.
