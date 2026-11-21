# L18 — Per-arrival expert compute (lens C), stance = literature

## Literature scan (papers/engines → exact? new here?)

- **PowerInfer-2 (OSDI 2024)** — polymorphic expert scheduling; a fine-grained I/O–compute pipeline streams expert
  weights and launches the expert FFN as pieces land, on whichever processor is free. **Exact** (scheduling only; the
  same multiply/add and the same combine). **Not new here in substance**: the shipped engine already overlaps
  *resident* experts with reads via `SPLASH_EXPERT_EXECUTION=overlap` / `ResidentSplitOverlap`
  (`ExpertExecution.hpp:36-53`, `ExpertStore.hpp:19-26`, `ExpertStore.cpp:4093-4117`; shipped flag `FACTS.md:10`).
  The missing-set extension was proposed and killed (`67…/01-codex-answer.md:17-21`, `70…/ideas/LOG.md:15-17`,
  `work/w0/w0-F8c-b.md:12`). Not in `reference/` (only `omlx`, `llama.cpp`, … are on disk).
- **LLM in a Flash (Apple, 2023/24)** — *windowing*: split a weight matrix into pieces that fit a small buffer,
  stream each piece from flash, compute a partial matvec, accumulate in a fixed order; overlap loading with compute.
  **Exact only with a fixed accumulation order**; **not new/applicable**: here one expert is ~2 MB and fits a
  2.006 MiB arena slot, staging is 0.220 GB (`FACTS.md:53,69`), so there is no too-large matrix to window — the
  GPU kernel already reads resident weights directly. No idea.
- **Fiddler (USENIX ATC 2023)** / **Klotski (ASPLOS 2024)** / **MoE-Lightning (DAC 2024)** / **MoE-Infinity
  (NSDI 2024)** — per-expert scheduling and pipelined prefetch/compute to hide transfer. **Exact** (no change to
  math or routing). **Not new here**: equivalent machinery already ships — shared pool + LRFU, 1-layer lookahead,
  read-ahead into free slots, resident-split overlap (`FACTS.md:10,73-81`; `ExpertStore.hpp:19-40`). Further
  per-arrival gating is on the dead list (`work/w0/w0-F8e-a.md:38-39`, `w0-F8e-c.md:126`).
- **Combine-order fact that makes any of this exact**: each expert's per-(row,column) result is a private register
  chain with compile-time operation order and is *batch-invariant* (live-row count changes only how many chains
  run, never their order) (`runtime/metal/kernels/common/moe_nm.h:9-16`). So dispatching a ready expert early cannot
  change its value; only the final cross-expert reduction order must be preserved (`01-codex-answer.md:19`).

## Idea records

### IDEA GPU-driven per-expert completion with fixed-order combine (Metal indirect command buffer)
- lens / stance: C/L18 — literature (PowerInfer-2 / LLM-in-a-flash device-driven streaming transplanted to Metal).
- mechanism: replace the *host* per-expert arrival gate with a GPU-side scheduler. Keep the fixed combine order: each
  ready expert's gate/up (+down) kernel writes its partial into its original slot; a final combine sums slots in the
  existing order. Use a bounded indirect command buffer / completion descriptor allocated once from existing scratch.
  This extends the shipped resident-only overlap to missing experts **without** a new host step.
- exact because: per-(row,column) math is batch-invariant and order-fixed (`moe_nm.h:9-16`); writing to the original
  slot and keeping the final reduction order (`01-codex-answer.md:19`) leaves every greedy token and the sampling
  distribution unchanged (no logit/probability touched).
- memory delta: +≤16 MB of command/descriptor buffers, carved from existing scratch; 0 net if reserved there. No
  arena, Cached Files or weight-copy change — total stays ≤10.7 GB (`FACTS.md:50-62`).
- gain arithmetic: BASE 168.2 ms/cycle, τ 2.055, 12.19 tok/s (`FACTS.md:12-15`). Missing-tile tail headroom is
  DERIVED ≤3.2 ms/cycle (`spec/splash-overlap-expert-wait/implementation_notes.md:48,54`) and the *entire* MoE GPU
  bucket is MEASURED 16.7 ms/cycle (`01-codex-answer.md:21`). Removing the ~3.5 ms host step
  (`implementation_notes.md:69`) leaves net = headroom: realistic 2.055/0.1650 = **12.45 tok/s** (DERIVED, +2.1%);
  absolute optimistic cap 2.055/0.1515 = **13.56 tok/s** (DERIVED, +11%). Hard ceiling from the frame: hiding *all*
  fixed G=32.73 ms gives only **14.7 tok/s** (`FACTS.md:131-133,136-139`). **Cannot reach 24.4 alone**; only a stack
  enabler alongside h=1 + SSD 6.69 + byte cuts → 23.1 (`FACTS.md:141-143`).
- dead-list check: closest dead = "release cold experts to the GPU individually as their reads finish"
  (KILL: `work/w0/w0-F8c-b.md:12`, `70…/ideas/LOG.md:15-17`) and "D2 per-expert arrival gating" (KILL:
  `w0-F8e-a.md:39, w0-F8e-c.md:126`, `implementation_notes.md:68-69`). Changed condition claimed: device-side enqueue
  removes the ~3.5 ms/cycle host step. **This does not lift it over any gate** — the headroom itself is ≤3.2 ms
  (~2.7%, below the 5% gate) and shipped overlap already measures 11.330 vs full 11.331 tok/s (~0%)
  (`implementation_notes.md:7,51,56`). Recommend KILL / do not promote.
- cheapest offline test: replay `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`ExpertStore.cpp:100`, cited
  `FACTS.md:149`) against per-expert GPU kernel timings from `dev/benchmarks/moe_staged_barrier_benchmark.mm`, with
  dispatch cost set to zero; kill if max hideable tail <6.2 ms/cycle (5% of 123.4 ms). Today it is ≤3.2 ms.
- confidence: low — the literature mechanism is real and exact, but on this shape the hideable window is 2–16 ms of
  a 168 ms cycle, and the closest variants are already dead.

## No other literature idea survives
Every literature method that maps to L18 (PowerInfer-2 / Fiddler / Klotski / MoE-Lightning / MoE-Infinity pipelining,
LLM-in-a-flash windowing) is either already shipped (`SPLASH_EXPERT_EXECUTION=overlap`, lookahead, read-ahead —
`FACTS.md:10,73-81`) or already killed (`w0-F8c-a.md:98`, `w0-F8c-b.md:12`, `w0-F8e-a.md:38-39`, `w0-F8e-c.md:126`).
The decisive fact is that overlap is not the missing lever at 10.7 GB: hiding *all* fixed time still gives only
14.7 tok/s (`FACTS.md:139`), and 2x needs byte cuts + SSD rate + overlap together (`FACTS.md:144-147`).
