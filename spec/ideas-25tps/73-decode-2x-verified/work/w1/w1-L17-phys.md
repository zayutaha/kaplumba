# w1-L17-phys — L17 (SSD idle-gap anatomy), stance: physicist

## Bound first (what L17 can give at all, from FACTS numbers)

BASE inputs: τ=2.055 (FACTS.md:15), x=472.6 MB/tok (FACTS.md:14) → B = 971.3 MB/cycle (DERIVED).
G=32.7255 ms/cycle fixed GPU+host, R=4.84 GB/s, f=0.301 (frame.py:9; FACTS.md:131,20-21).
SSD service io = B(1−f)/R = 971.3×0.699/4.84 = **140.3 ms/cycle** (DERIVED). wall = 173.0 ms →
11.88 tok/s model vs 12.19 measured (frame.py:28; FACTS.md:12).

- **Absolute ceiling: hide all of G behind the read window (h=1)** → wall = max(G, io) = 140.3 ms →
  **14.65 tok/s** (frame.py:38; DERIVED). Calibrated ×(12.19/11.88) ≈ **15.0 tok/s**, i.e. **+20%**.
  L17 alone cannot reach 24.4. frame.py:39-42 shows h=1+R=6.69+remove-12.4%-unused-prefetch = 23.1,
  and that still needs the byte cuts from other lenses.
- Caveat: the `h` extension in frame.py:6-7 is explicitly **NOT calibrated**; o was fitted at 0
  (speed_model.py:27,77). The 14.65 is an upper bound on a mechanism not yet shown to exist, not a forecast.

## Realisable part (why the ceiling is mostly unreachable)

The idle is **not** in demand waits: device 0.3% idle inside demand waits, disk 92% busy of its window,
idle only 5.5 ms/cycle (w0-F8e-a.md:23; w0-F8c-b.md:20). The ~20% idle is "during GPU compute when no
read is wanted" (w0-F8e-a.md:23) — it is **causal dependency**, not a scheduling defect. Filling it needs
speculative reads, and that whole family is dead: depth>1 lookahead, PREFETCH_LIMIT, reader-count sweep,
early submit, speculative-read depth cap (w0-F8e-a.md:18-23); perfect prefetch+Belady at 16 GB =
24.68 tok/s *greedy* is itself a ceiling (w0-F8e-a.md:20). The shipped expert-wait overlap already
extracts ~0% more (11.330 vs 11.331, w0-F8e-a.md:38); per-arrival gating ≤3.2 ms/2.7%, shared slices
early ≤2 ms/1.6% (w0-F8e-a.md:39); D12 spare headroom 3-6 ms/cycle (SIXTY_SHORTLIST.md:93,
w0-F8c-c.md:22). Only the 5.8 ms host pickup+signal+submit gap survives as a small stackable item
(w0-F8c-c.md:57, w0-F8e-a.md:40). **Realisable h ≈ 5.8/32.73 = 0.18 → ~12.6 tok/s calibrated (+3.5%).**

---

### IDEA 1 — Measure the 10.7 GB SSD busy/idle split; close R1's last missing fact and fix the h-bound
- lens / stance: L17 / physicist
- mechanism: Enable the shipped `SPLASH_EXPERT_SLOT_TRACE` (read_start/finish events, ExpertStore.cpp:100 —
  FACTS.md:148-149) and join it with the saved real 107,040-read trace
  (`70-sixteen-at-10gb/ideas/SHORTLIST.md:96-98`). Compute (a) SSD busy fraction of each cycle, (b) which
  phase each read-idle gap falls in (demand wait / GPU compute / host submit), (c) realised
  h = hidden fixed ms / G. Read-only analysis; no engine change.
- exact because: observation only — routing, reads, compute, combine order and sampling untouched.
- memory delta: 0 MB (analysis on saved data).
- gain arithmetic: not a speed change. It supplies the one R1 fact still missing ("SSD busy % at
  10.7 GB is NOT measured", FACTS.md:148) and bounds the lens: h=1 → 14.65 tok/s model ≈ 15.0
  calibrated (DERIVED from FACTS.md:14-15,131; frame.py:9,38) = +20% ceiling, < 24.4.
- dead-list check: not previously measured at 10.7 GB (FACTS.md:148 open). Nearest dead work is
  60 Idea 2 / demand-barrier tracing (w0-F8c-b.md:20, w0-F8e-a.md:23), measured at a different config;
  changed condition = 10.7 GB, τ 2.055, f 0.301, never traced.
- cheapest offline test: group the 107,040 reads by *real* cycle (not `cycle=0`, a prefill artifact —
  SHORTLIST.md:96-98), integrate read_start→finish into busy ms, compare to G=32.73 and io=140.3.
  If measured idle ≪ 20% of the cycle, the entire lens is smaller than modeled.
- confidence: **high** — the bound is arithmetic on calibrated constants; only the trace reading is new.

### IDEA 2 — Move the 5.8 ms host finalize→submit gap into the open read window (stackable +3.5%)
- lens / stance: L17 / physicist
- mechanism: Host pickup+signal 3.48 ms + finalize→submit gap 2.28 ms = 5.8 ms/cycle (FACTS.md:46-47;
  w0-F8c-c.md:57). The shipped 1-layer lookahead has already issued layer l+1's demand reads, so build
  the next command encoder / read plan during the still-open read window (double-buffered encoder,
  reader-signalled events). Expert combine order and sampling stay fixed.
- exact because: only host scheduling moves into an idle window; the set of experts read, their order
  and the acceptance/sampling rule are unchanged.
- memory delta: one extra command encoder + event array, <~10 MB, inside the fixed 0.220 GB staging
  (FACTS.md:54); total stays ≤10.7 GB.
- gain arithmetic: hidden = 5.8 ms → h = 5.8/32.73 = 0.177; wall = 173.0 − 5.8 = 167.2 ms →
  1000×2.055/167.2 = 12.29 tok/s model vs 11.88 BASE = **+3.5%** (DERIVED); calibrated ≈ 12.6 tok/s.
  Zero-host ceiling +15.5% (w0-F8c-c.md:57) is a ceiling, not realisable.
- dead-list check: closest = "one command buffer + reader-signalled events" and 60 Idea 4, both killed
  at a +3-5% / 1.85% ceiling with host gap 5.8 ms (w0-F8c-c.md:57, w0-F8b-b.md:34-35, w0-F8e-a.md:40).
  No changed condition invalidates the kill — proposed explicitly as a small *stackable* item, not a
  path to 24.4; it cannot pass a 5% standalone gate.
- cheapest offline test: from `splash-exactness-recheck/evidence/{T,auto}/cycles.jsonl` (FACTS.md:107)
  measure finalize→submit duration distribution and confirm 5.8 ms/cycle at 10.7 GB; if <2 ms, drop.
  Sabotage: force the encoder build to serialize and confirm the sim's hidden-ms returns to 0.
- confidence: **low** — measured ceiling sits below the 5% gate; value only inside a stack.

**No third idea.** Every other way to fill the SSD-idle window (deeper lookahead, reader count,
speculative depth, demand-barrier removal, per-arrival gating, shared-expert early, PLE gather off path)
is on the dead list (w0-F8e-a.md:18-23,38-40; 72 T07 D30 KILL, 72/tasks.md:30-33), and the user forbids
the one that would work — growing Cached Files / the arena. L17's honest contribution is a **+20% hard
ceiling (≈15.0 tok/s) and a ~+3.5% realisable sliver (≈12.6 tok/s)**: necessary inside a stack, never
sufficient for 24.4 on its own.
