# L39 — Engine archaeology 2 (stance: archaeologist)

Scope: thresholds/limits inherited from the 15–16 GB config that may be wrong at 10.7 GB.
All engine paths are read-only from `~/.kaplumba/dev/wt-59-t4i` (HEAD dfcca31); shipped config from
`~/.kaplumba/bin/splash-chat`. No model loaded, no build, no edit outside this report.

## Why this lens exists, and what the archaeology shows

The launcher literally labels its ENGINE_ENV the *"tuned 16 GB config"* (`splash-chat:4,24`), so every
reader/prefetch margin below was chosen for a bigger arena and carried over unchanged to the 4738 MiB /
2362-slot arena (FACTS:53). That is a real archaeological mismatch, but the knobs have mostly been A/B'd
already, and the read-ahead path is partly arena-aware already, which kills the "frozen 15 GB constant"
premise for the admission logic.

### The four named knobs, checked against source and live evidence

| knob | shipped (10.7 GB) | source default / bound | live evidence → verdict |
|---|---|---|---|
| `SPLASH_EXPERT_PREFETCH_LIMIT` | 10 (`splash-chat:30`) | default 6, clamp 0–16 (`ExpertStore.cpp:2146,2264,2394,3517,3277`) | 69 @11.46 GB: 16 → 12.41 vs control 12.09–12.54 = noise (`69…/implementation_notes.md:337`; `w0-F8c-a.md:57`). 60 @15 GB: 14 +2% inside spread, 3/6 noise (`w0-F8e-a.md:18`). Only unrun cell: 4/6 **down-sweep at 10.7 GB with page-cache L2 on** — 46 R0 was scripted but never executed (`46…/implementation_notes.md:26-28`). |
| `SPLASH_AHEAD_READERS` / `SPLASH_SSD_READERS` | 6 / 8 (`splash-chat:31`) | `kAheadReaders=8` (`ExpertStore.cpp:294,2989`), `kSsdReaders=32` (`SsdReaders.hpp:58`) | 69 @11.46: 12/16 → 12.48 = noise (`69 notes:336`). 60 @15: AHEAD 8 **−4.6%** (15.04 vs 15.76), AHEAD 4→2 raised demand 2.96→3.30 GB/s but bytes +20% and tok/s 14.90→14.30 (`w0-F8e-a.md:21`, `w0-F8b-b.md:22`). Dead list "reader count" (`README.md:28`). |
| read-ahead **depth** | 1 (default, not overridden; `ExpertLookahead.hpp:20,63-74`; DEEP_LIMIT 8 at `:77-88`, DEEP_INFLIGHT 16 at `:91-102`) | 1 | depth>1 LIVE 12.25 vs 13.37 tok/s (−8%), +11 MB/token (`46 notes:14`, `w0-F8b-b.md:13`); read-ahead OFF 10.05 vs bounded:1 10.95 → keep ON (`w0-F8e-c.md:83`). Deeper chain is dead (`FACTS:115`). |
| slot **margins** | `SPLASH_PREFILL_SLOT_MARGIN=8` (`splash-chat:42`) vs default 32 (`RuntimeArenas.hpp:104-107`) | — | TTFT lever from spec 42 (5 prefill rows/cmd, −30..−50% TTFT), not decode (`42-ttft-gap/implementation_notes.md:9-18`). Pool floor ≤+0.5% (`46 notes:16-25`); D04/D06 killed (`72 tasks.md:34-37`). |

**Structural finding that closes half the premise:** read-ahead group count is already arena-derived.
`room = freePlaces − plan.reserve` with `plan.reserve = plan.capacity` (`ExpertStore.cpp:2949,3718,3735`),
so at 2362 slots the engine admits fewer speculative groups than at ~4464 (15 GB, FACTS:91). There is no
fixed 15 GB slot margin left in this path; it cannot be "wrong" at 10.7 GB.

**Another 16 GB-era constant, no headroom:** `scheduledReadBudget = 128 MiB`, `scheduledDemandReserve =
64 MiB`, commented *"holds 32 expert reads at the 4 MiB piece size"* (`RuntimeResources.mm:734-744`;
`WeightImages.hpp:19` `kLoadStepBytes = 4 MiB`). Shipped runs 8 readers and a 1 MiB ahead piece
(`ExpertStore.cpp:293`). But a demand wave is ~8.3 MB/layer (DERIVED, `w1-L19-arch.md:13` from FACTS:13-15,65,70),
8× below the 64 MiB reserve, so the budget is never the binding constraint — retuning it yields 0.

**Bottom line:** this family cannot deliver 2x. The deterministic ceiling of *deleting all unused prefetch*
is 13.2 tok/s (FACTS:142) — +1.0 over BASE 12.19 — and every live threshold A/B is flat or negative.
Two records below survive only as cheap, honest experiments, not as paths to 24.4.

---

### IDEA A — Down-sweep PREFETCH_LIMIT at 10.7 GB with page-cache L2 on
- lens / stance: L39 / archaeologist — the one env knob inherited from the 16 GB config whose *down*-sweep
  was written (46 R0) but never executed.
- mechanism: `SPLASH_EXPERT_PREFETCH_LIMIT` caps speculative experts per read-ahead block
  (`ExpertStore.cpp:2146,2264,2394,3517`; default 6, shipped 10). Set 4 and 6 in `ENGINE_ENV` and ABAB
  against 10 at the guarded 10.7 GB config. Target: the 80.78 GB **unused prefetch = 12.4% of all reads**
  (FACTS:13). No engine change. Optional add-on: `SPLASH_EXPERT_READ_AHEAD=bounded:6` — parser at
  `ExpertReadAhead.hpp:12,26-27,45-51`, enforced at `ExpertStore.cpp:2953-2955`; implemented, never shipped;
  both knobs cap the same speculative-read set.
- exact because: read-ahead only stages *predicted* experts; the exact routes and expert weights are unchanged.
  Unstarted speculative reads are cancelled when demand routes that expert (`ExpertStore.cpp:2876-2905`;
  queue order in `46 notes:9`); completed ones are harmless staged bytes, not a different computation.
  Router logits, expert math, candidate ranking and `u·q < p` acceptance are untouched.
- memory delta: 0 MB (fewer in-flight reads; 2362-slot arena and 0.220 GB staging unchanged). Cached Files
  can only fall, which satisfies A3.
- gain arithmetic: BASE 472.6 MB/token, wall `14.76 + 0.142·MB` ms (FACTS:24) = 81.85 ms/token (FACTS:14).
  Unused prefetch = 80.78 GB / 1377 tok = **58.7 MB/token** (DERIVED from FACTS:13). If *all* vanished:
  413.9 → 73.5 ms → **13.6 tok/s (+11.6%)**; FACTS frame:132 quotes 13.2 for −12.4% bytes — consistent.
  But `bounded:8` at 15 GB cut group starts 52,243→31,330 while **prefetch bytes stayed 23.4/20.8 GB**
  (`w0-F8e-a.md:18`): if bytes do not fall, the gain is **0**. This is a bound, not a forecast; even the
  bound is 13.6 vs the 24.4 target.
- dead-list check: closest kills — 69 `PREFETCH_LIMIT=16` (noise @11.46) and `bounded:4`/`limit:4`
  (5.90 tok/s, resume 380→8424 ms @15 GB, `w0-F8e-a.md:17`). Claimed changed condition: 52.0% hit
  (FACTS:14) + page-cache L2 f=0.301 at 0.142 ms/MB vs 0.2068 flags-off (FACTS:20-24). **This refutes
  rather than revives**: at 96.1% hit 90.4% of prefetch was unused (`w0-F8e-a.md:6`), at 10.7 GB only
  12.4% is (FACTS:13) — trimming is *less* valuable here. Re-proposal is justified only as filling an
  untested cell, not as a positive expected value.
- cheapest offline test: spec 46 R0 is already scripted — one command at `46 notes:28` (3 arms, no build).
  Before GPU time, run the offline attribution spec 40 requests — unused prefetch "by rank position under
  PREFETCH_LIMIT padding" (`40-agy-offline-sims/spec.md:14`) — on `~/.kaplumba/scratch/r38/cap4` `precise.bin`
  (`46 notes:10`). If ranks 7–10 contribute <2 MB/token of unused reads, kill with no live run.
- confidence: **low** — every 15/16 GB bounded/limit screen was null or negative, `bounded:8` cut group
  count without cutting bytes, and the changed condition lowers the expected value.

### IDEA B — `SPLASH_PACKED_MERGE=spec` (half-built, flag-gated off, never run)
- lens / stance: L39 / archaeologist — a three-mode flag shipped off; only the *all-reads* mode was ever
  A/B'd, and it lost. The `spec` mode is a distinct, untested cell.
- mechanism: `SPLASH_PACKED_MERGE` = Off/All/Speculative (`PackedMerge.hpp:11-18`, parsed at
  `ExpertStore.cpp:1752`); `spec` merges one expert's gate/up/down into **one preadv for speculative reads
  only**, demand keeps three reads (`PackedMerge.hpp:44-49`, `ExpertStore.cpp:1752-1770`). One env line.
  At 10.7 GB prefetch is 383.50/650.76 = **58.9% of all bytes** (FACTS:13), so the saving would apply to
  the majority of reads. Padding gaps go to staging tail slack, never a neighbouring expert
  (`PackedMerge.hpp:44-49,68-78`).
- exact because: identical bytes land in identical staging destinations; the merged read covers the same
  per-projection ranges plus page padding discarded into slack. No expert, router, or sample changes.
- memory delta: 0 MB (tail slack already exists inside staging; `PackedMerge.hpp:44-49`).
- gain arithmetic: 115.8 prefetch reads/token (383.5 GB ÷ 2.405 MB avg ÷ 1377 tok, DERIVED from
  FACTS:13,70); merging removes ~2 syscalls/read ≈ 232 syscalls/token. At a GUESS of 1–2 µs/syscall that
  is 0.23–0.46 ms/token = **≤0.6% of 81.85 ms** (DERIVED/GUESS). Against that: `all` mode ran −27% tg/s
  (10.63 vs 14.57) and +7% MB/token (`w0-F8b-b.md:26`), and 69 ABAB 11.95/11.52 vs control 12.09–12.34
  (`w0-F8c-a.md:55`); at 0.142 ms/MB the +7% (33 MB/token = +4.7 ms/token) padding penalty is ~10× the
  syscall saving.
- dead-list check: closest kills are exactly the `all`-mode results above. Changed condition: `spec`
  limits merging to speculative reads and the 10.7 GB build has page-cache L2 — but both kills were
  byte-driven, and bytes are the binding constraint here too (`FACTS:20-24`), so the changed condition
  does not rescue it.
- cheapest offline test: zero-GPU byte check — run `planPackedReads` (`PackedMerge.hpp:53+`) over packed
  expert file offsets for one cycle and compare total bytes read for Off vs Speculative. If `spec` adds
  >1% bytes (padding), kill immediately; no model load needed.
- confidence: **low** — distinct flag variant and cheap to test, but the measured byte penalty of the `all`
  mode dominates the microsecond-scale syscall saving in a byte-bound regime.

---

**Recommendation to coordinator:** mark L39 as bounded-out (≤+1.0 tok/s, realisable ≈0, every named knob
already A/B'd). Do not spend an implementation stage here. The 2x gap must come from the `f`, `h`, `R`, or
`τ` lever families (FACTS:144-149); L39 can at best remove ~12.4% of read bytes, which the frame already
values at 13.2 tok/s.
