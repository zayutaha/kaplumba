# L40 — interactions of shipped flags at the smaller arena, stance `integrator`

Read in full: WORKER-RULES, LENSES, FACTS, spec.md, README.md, SIXTY_SHORTLIST.md, 72 tasks.md. Read-only:
`~/.kaplumba/bin/splash-chat`, `wt-59-t4i/runtime/model/{ExpertStore.cpp,ExpertReadAhead.hpp,ExpertLookahead.hpp,ExpertBlockPolicy.hpp}`,
`69…/BASE_1/result.json` (status_delta commands shown below), engine spec notes, `work/w1/w1-L39-inte.md`.
No model, no build, no edit outside this file.

## Integrator read: the measured interaction and what the shipped stack hides

**All decode prefetch is lookahead speculation; 21% of it is wasted.** Per-turn `status_delta` from
`69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json` (MEASURED, command output extracted this session):
decode `read_ahead_timing.speculative.read_bytes` = 104.79/109.26/58.04/111.40 GB and
`speculative.unused_bytes` = 22.33/23.80/12.43/22.23 GB per turn; the corresponding `continuation`
counters are all zero. Totals: prefetch 383.50 GB, unused 80.78 GB = **21.1% of speculative bytes,
58.7 MB/token** (DERIVED; 1377 tokens, FACTS.md:13). Prefill is the mirror image — 100% `continuation`,
0 unused. So L40 is not "prefetch is bad": one shipped flag family owns the entire decode prefetch budget,
and its waste is the only reducible byte pool (bytes that are *useful* would be re-read as demand anyway).

**What the shipped stack does that blocks this lens:**
1. `SPLASH_LOOKAHEAD_PARTIAL=1` + `SPLASH_EXPERT_EARLY_AHEAD=1` + `DEFER_AHEAD_WAIT=1` +
   `LOOKAHEAD_REUSE_DOWN=1` (`splash-chat:31-34`) are a single coupling: the chain supplies the predictions,
   early-ahead issues them, defer-wait hides their lateness, and reuse-down ties the chain to the exact pass.
   You cannot turn off "the expensive part" with one flag — disabling the chain also loses 79% useful
   prefetch and the reuse benefit.
2. `SPLASH_LOOKAHEAD_ROWS` defaults to `SPLASH_TARGET_VERIFY_ROWS` = 8 (`ExpertLookahead.hpp:33-36,107-117`;
   used at `ExpertStore.cpp:2152,3524`), while shipped adaptive sampled verify uses ≈2.3 rows
   (FACTS.md:15). The chain therefore carries 8 rows on every layer for a ~2.3-row exact pass — a 15 GB
   default inherited into the smaller config. This is the cheapest flag-only L40 test available.
3. The waste is unobservable online: `correctButLatePredictions` is counted (`ExpertStore.cpp:1396-1397`),
   but the deferred wait is untraced and per-read expert id / consumed flags are absent
   (`35-late-prediction-rescue/implementation_notes.md:9-11,15-16,66-69`). Every prior cap A/B therefore
   tuned a knob without seeing the quantity it was supposed to control. `SPLASH_EXPERT_PREFETCH_LIMIT=10`
   is a *named-expert* cap (`ExpertStore.cpp:2146,2394-2408,3517`), not the speculative *group* budget
   (`baseline` mode leaves `maxSpeculativeGroups=0`, `ExpertReadAhead.hpp:14-18`; group cap only under
   `bounded:N`, `ExpertStore.cpp:2953-2955`) — see w1-L39-inte for the occupancy half of this mismatch.

Gain arithmetic below uses `model/frame.py` (G=32.7255 ms, R=4.84 GB/s, f=0.301, τ=2.055, x=472.6;
command run this session: BASE 11.88 vs measured 12.19, cut-unused x=413.9 → 13.21 at h=0, → 23.12 at
h=1,R=6.69). All frame outputs are DERIVED and inherit its ~3% calibration offset.

---

### IDEA 1 — Set `SPLASH_LOOKAHEAD_ROWS` to the adaptive verify width (1–2), not 8
- lens / stance: L40 × B/L13 (rejected rows) and D/L26 (chain cost) — integrator: the chain's row count sets
  both the speculative set size and a per-layer GPU tax, so one flag buys two different levers.
- mechanism: shipped sampled verify commits ≈2.3 rows/cycle (FACTS.md:15), yet `lookaheadRows()` defaults
  to 8 (`ExpertLookahead.hpp:107-117`) and overrides the adaptive `rows` argument at
  `ExpertStore.cpp:2152,3524`. Set `SPLASH_LOOKAHEAD_ROWS=1` (row 0 is always retained,
  `ExpertLookahead.hpp:34-35`), then 2; if it wins, wire the default to the adaptive row count. No build for
  the first test — it is an env flag already parsed. The chain then carries only rows the exact pass will
  really verify, shrinking both its GPU front-half work and the speculative read-ahead set.
- exact because: the chain is provisional — "the exact pass rewrites every buffer the provisional
  dispatches write before it reads it" (`ExpertLookahead.hpp:6-8`); fewer rows cannot change exact routing.
  `REUSE_DOWN` still reuses tiles produced by the same kernel/inputs (`splash-lookahead-partial/
  implementation_notes.md:13`, greedy identity PASS). Speculative reads are advisory only.
- memory delta: 0 MB to arena/staging; lookahead scratch+route sets were +1.46 MB on at 15 GB
  (`splash-lookahead-partial/implementation_notes.md:7`), so a smaller row count can only reduce it.
- gain arithmetic: (a) GPU part — chain cost was **inferred, not measured**, at ~25–27 ms/cycle @15 GB
  (`splash-lookahead-partial/implementation_notes.md:12`, GUESS); 8→2 rows might remove 7.5–18.75 ms/cycle
  (GUESS), giving 12.42–13.32 tok/s vs frame BASE 11.88 at h=0 (DERIVED). Under h=1 this part is worth
  zero because G is hidden — it *competes* with the overlap lever, not additive to it. (b) byte part —
  only the 58.7 MB/tok unused pool is removable: 13.21 tok/s at h=0, 23.12 at h=1,R=6.69 (DERIVED,
  FACTS.md:141-142). The two must not be added in the h=1 regime.
- dead-list check: "deeper lookahead chain" and "wavefront verify" are dead (FACTS.md:116; README.md:17) —
  they *added* depth/reordered verification; this *shrinks* an 8-row chain to a 2.3-row verify, a condition
  created only by the later adaptive-sampled flag (FACTS.md:10). `lookahead-partial` was KILL as a speed
  lever @15 GB (`.../implementation_notes.md:8`); changed condition: 10.7 GB speculative waste is 21.1%
  (MEASURED above) vs 32% useful share @15 GB (`35…/notes.md:41`), and the 8-row default was never A/B'd
  against a 2-row verify at either size (NOT FOUND).
- cheapest offline test: `~/.kaplumba/data/draft-proofreader/draft_reference.bin` + `routes.jsonl`
  (FACTS.md:104-105): replay the provisional route set for rows ∈ {1,2,8}, report speculative set size vs
  actual per-block misses and the share of issued bytes belonging to rows that end up rejected. Sabotage:
  force row count 8 in the scoring function and confirm the row-1 advantage disappears. No model load.
- confidence: **med** — flag exists and exactness is well supported; the GPU-ms share is inferred and the
  h-regime interaction is unresolved.

### IDEA 2 — Per-layer latch using the existing `correctButLatePredictions` counter to suppress early issue
- lens / stance: L40 × C/L17+L19 — integrator: a timing signal turns "keep the SSD busy" from a reader-count
  problem into a work-selection problem (the pair is feedback × queue discipline).
- mechanism: with `EARLY_AHEAD=1`/`DEFER_AHEAD_WAIT=1` shipped ON, add a 48-entry latch fed by the already
  counted `correctButLatePredictions` (`ExpertStore.cpp:1396-1397`): when a layer's speculative reads are
  late above threshold, skip that layer's *next-block early issue* (`ExpertStore.cpp:2144-2170`) while
  keeping demand-first submit and the deferred wait. Suppressed work is simply never issued; it is not
  queued for later. This is a different lever from AHEAD_READERS (no extra concurrency).
- exact because: only the issue time/presence of advisory reads changes; all routed experts are still read
  demand-first (`ExpertStore.cpp:2124-2146`), no kernel, routing, verify row or q changes.
- memory delta: 0 MB (+48 bytes of state); fewer in-flight groups, so staging pressure can only fall.
- gain arithmetic: 15 GB trace: 32.9% of spec reads finish after consume, 76.7% of batches have a late
  last read, 14.7 ms/cycle is the **upper bound** on host stall (`35…/notes.md:32,39,43-44`; MEASURED at
  15 GB, trace 15.36 tok/s — `splash-ssd-fill-gaps/evidence/t2-base/summary.txt:2`). At 10.7 GB's
  168.2 ms/cycle (FACTS.md:15), 100% realisation ⇒ +9.6% ⇒ 13.4 tok/s; 30% ⇒ +2.7% ⇒ 12.5 tok/s
  (DERIVED). Realisable share @10.7 GB is a GUESS — no late-read trace at this arena exists (NOT FOUND).
  Its strategic value is the h lever: removing late speculative queueing is one way to make h>0 physical.
- dead-list check: reader count (AHEAD_READERS=8, −4.6%, `35…/notes.md:63`; FACTS.md:117) and
  demand-priority (README.md:10, already shipped) — changed condition: this *removes* speculative work using
  a per-layer signal that exists today, rather than adding readers or reprioritising the same work. Spec 35
  was KILL only because its three required trace fields were missing (`35…/notes.md:66-73`); the latch uses
  a counted signal, not those fields.
- cheapest offline test: replay `splash-ssd-fill-gaps/evidence/t2-base/trace.csv.gz` at batch level
  (`35…/notes.md:20-24`): per-layer late fraction, simulate suppression, report spec bytes suppressed and
  demand lead-time change. Caveat: no expert id in that trace (`35…/notes.md:15-16`) — block-level only;
  do not claim per-expert coverage. Sabotage: latch always off and confirm predicted stall returns to 14.7.
- confidence: **low-med** — upper bound measured, 10.7 GB attribution missing.

### IDEA 3 — Per-block speculative budget from the saved lookahead P/R log (stackable minor)
- lens / stance: L40 × F/L44 — integrator: Idea 1 shrinks the set, this targets what remains; the pair
  multiplies because a smaller, better-aimed set wastes fewer of its bytes.
- mechanism: `ExpertStore::lookaheadReport` already prints per-block provisional vs "today" router P/R
  (`ExpertStore.cpp:2447-2470`). Saved log (`splash-lookahead-partial/evidence/gate-log-1024.txt`) shows
  provisional P=0.882/0.938/0.886 vs baseline 0.208/0.331/0.132 for blocks 1–3 (MEASURED @15 GB, gate
  mode). Replace the uniform speculative cap with a small 48-entry per-block budget ∝ P_prov − P_base,
  spending fewer read-ahead bytes where the chain adds least over the baseline router. Advisory only.
- exact because: changes only which speculative experts are read early; exact pass unchanged.
- memory delta: 0 MB (+48-byte constant table).
- gain arithmetic: cannot exceed the 58.7 MB/tok unused pool (13.21 tok/s at h=0; 23.12 at h=1,R=6.69,
  DERIVED) — its whole value is reaching more of that bound than a uniform cap. Realisable share GUESS: no
  10.7 GB P/R log exists (NOT FOUND).
- dead-list check: "draft-guided retention oracle ceiling +3.5%, DEAD" (README.md:37) and per-layer slots
  (SIXTY_SHORTLIST.md:124, D29 shipped) — changed condition: this changes speculative *issue*, not retention
  or slot allocation, and uses per-block P/R actually measured rather than a heuristic.
- cheapest offline test: parse the gate log + `routes.jsonl`, compute per-block unused-speculative share,
  simulate uniform vs per-block cap under LRFU@2362; report bytes/token and hit. Sabotage: give every block
  the mean cap and confirm the per-block advantage vanishes. No model load.
- confidence: **low** — P/R log is 15 GB gate mode; likely a stackable minor, not a path to 24.4.
