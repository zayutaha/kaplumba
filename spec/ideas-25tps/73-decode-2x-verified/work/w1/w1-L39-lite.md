# w1-L39-lite — L39 (thresholds/limits tuned for 15 GB), stance: literature

Read: WORKER-RULES, LENSES, FACTS, spec.md, README.md, 67 spec.md, SIXTY_SHORTLIST.md,
72 tasks.md, the shipped `~/.kaplumba/bin/splash-chat`, engine source in `wt-59-t4i`
(`ExpertStore.cpp`, `ExpertReadAhead.hpp`, `ExpertLookahead.hpp`, `SsdReaders.hpp`,
`RuntimeArenas.hpp`), and `reference/omlx/docs/MoE_Expert_Offload.md`.
No model loaded, no build, no edit outside this report. Paper mechanisms are recalled from knowledge
(the stance forbids web); **no paper's claimed speedup enters the gain arithmetic** — every number
below is cited `path:line` or labelled DERIVED/GUESS.

## Verdict: 0 idea records.

Reason: literature agrees with the archaeologist/physician on this lens — these constants should be
capacity- and feedback-derived, but (a) the engine already derives the part that matters from arena
capacity, (b) every named knob has an A/B kill, (c) the byte saving the whole family can produce is
bounded at **+1.0 tok/s (13.2 vs BASE 12.19)**, and even perfect overlap + SSD ceiling + the byte cut
is **23.1 tok/s < 24.4** (`FACTS.md:141-142`). No changed condition predicts a gain above spread.
Detail below.

## 1. Literature map of the exact L39 knobs

| L39 knob (shipped @10.7 GB) | literature precedent (paper/engine; from memory unless cited) | what the literature says the value should be | exact? | new here? |
|---|---|---|---|---|
| `SPLASH_EXPERT_PREFETCH_LIMIT=10` (`splash-chat:30`; default 6, clamp 0–16 at `ExpertStore.cpp:2146,2264,2394,3517`) | **MoE-Infinity** (ATC'24), **MoE-Lightning** (PPoPP'24), **ProMoE** (ATC'25): expert prediction feeds a *bounded* prefetch buffer; the cap tracks free memory and prediction confidence, not a fixed 15 GB constant. oMLX on disk uses a derived in-flight bound `IO_BATCH = 4 × IO_WORKERS`, default 12 workers (`reference/omlx/docs/MoE_Expert_Offload.md:38-43`). | cap = function of free slots and observed waste; no paper supports a fixed 10 | yes — prefetch only stages bytes; oMLX states the two tuning vars "neither changes what is computed" (`…:38`) | **no** — `bounded:N` parser already exists (`ExpertReadAhead.hpp:12-18,42-55`, off at `splash-chat:28`); `room = freePlaces − reserve` is already arena-derived (`ExpertStore.cpp:2949`); limits 3/6/10/14/16 all measured flat or worse (`w0-F8e-a.md:18`, `w0-F8e-b.md:23`, `69…/implementation_notes.md:337`) |
| `SPLASH_AHEAD_READERS=6`, `SPLASH_SSD_READERS=8` (`splash-chat:31`; defaults `kAheadReaders=8`, `kSsdReaders=32` at `ExpertStore.cpp:294`, `SsdReaders.hpp:58`) | same oMLX table (`…:42-43`); **LLM-in-a-flash** (Apple'23) and **Fiddler** (ASPLOS'24): reader count sized to the bandwidth curve and to the number of blocks in flight. On-disk measurement on another Mac: 460 KiB reads 8.1 GB/s @4 threads, 12.5 GB/s @16 (`SsdReaders.hpp:52-57`). | threads = smallest count that saturates the device | yes — thread count changes no byte value | **no** — 72 T05 already found the local curve saturates: 6.47 GB/s @8, 6.70 @16, 6.69 sweeper (`FACTS.md:86`, `72…/tasks.md:23-25`); reader sweeps 4/8/16 flat, `AHEAD_READERS=8` −4.6% (`w0-F8b-b.md:22`, `w0-F8e-b.md:22`, dead list `README.md:28`) |
| read-ahead depth 1 (`SPLASH_LOOKAHEAD_DEPTH` unset → 1, `ExpertLookahead.hpp:20,63-74`; `DEEP_LIMIT=8`, `DEEP_INFLIGHT=16`, `:77-102`) | **ProMoE**, **Pre-gated MoE** (ISCA'24), **PowerInfer-2** (OSDI'24): gate/lookahead depth sized to hide the load latency (little's law), but only while the extra provisional compute is cheaper than the bytes it saves. | depth ≥ bandwidth-delay product, capped by compute cost | yes for I/O; provisional routes are rewritten before use (`ExpertLookahead.hpp:6-8`) | **no** — depth>1 measured −8% live, +11 MB/token (`FACTS.md:115`); `SSD_SPEC_DEPTH` 3/4 +0.3/+0.5% inside spread (`w0-F8e-b.md:27`); speculation OFF −5.4% (`w0-F8e-b.md:26`) |
| `SPLASH_PREFILL_SLOT_MARGIN=8` (`splash-chat:43`; default 32, `RuntimeArenas.hpp:104-120`) | **oMLX** expert-boundary prefill chunking (`reference/omlx/docs/MoE_Expert_Offload.md:59-65`) and **Klotski** (block-level layout): reserve slots so one chunk holds each expert's routes once. | margin derived from `expertsPerToken` and minimum slots — exactly the engine's formula `safeSlots = minimumSlots − margin; safeRows = safeSlots / expertsPerToken` (`RuntimeArenas.hpp:116-120`) | yes — changes only how many prompt rows share a command | **no** — already retuned from 32→8 for TTFT (spec 42, `splash-chat:42-43`); it bounds *prefill* rows and cannot change decode bytes, τ or cycle time (`w1-L39-phys.md:73-75`) |
| 16 GB-era fixed I/O budgets: `kAheadPieceBytes = 1 MiB` (`ExpertStore.cpp:293`), scheduled read budget 128 MiB / demand reserve 64 MiB (commented "holds 32 expert reads at the 4 MiB piece size", `RuntimeResources.mm:734-744`) | **LLM-in-a-flash** row/column "bundling" and **EdgeMoE** block loading: read granularity should be chosen from the SSD efficiency curve, not from an old piece count. | largest piece that does not amplify bytes | yes — same bytes, different syscall grouping | **no** — 256K spec pieces −5%, 128K −7%, demand 524K = default (`w0-F8e-b.md:25`); a ~8.3 MB demand wave is 8× below the 64 MiB reserve, so the budget is never binding (`w1-L39-arch.md:29-33`) |

The on-disk oMLX engine is the one literature source I can cite with `path:line`: it exposes exactly
the two reader/prefetch knobs ("neither changes what is computed", `…:38-43`) and separately reports
LRU→optimal decode-prefetch headroom of +17 pp hit rate at low residency (`…:79-81`). That is a
*prefetch* ceiling on another engine, consistent with our own Belady gap of 21.1 pt
(`FACTS.md:91`) — neither is a 2x mechanism.

## 2. Frame bound — why even a perfect literature retune misses 24.4

All three quantities L39 can touch are the byte/overlap family, not τ and not the resident set:
- Unused prefetch = 80.78 GB = **12.4% of all reads** (`FACTS.md:13`); 472.6 MB/token
  (`FACTS.md:14`). Removing all of it ⇒ 413.9 MB/token (DERIVED); at the flags-on marginal
  0.142 ms/MB (`FACTS.md:24`) ⇒ 73.5 ms/token ⇒ **13.6 tok/s** (DERIVED), and the calibrated frame
  quotes 13.2 (`FACTS.md:141`).
- Perfect overlap (`h=1`) alone 14.7, SSD at 6.69 GB/s alone 15.3, both 20.3, both plus the byte cut
  **23.1 tok/s** (`FACTS.md:138-142`) — 1.3 tok/s (5.3%) short of 24.4, and that bound already
  assumes perfect prediction and perfect overlap, neither of which a cap or thread count delivers.
- The realistic part is ≈0: at 96.1% hit, 90.4% of prefetch was unused and `bounded:8` cut group
  starts 52,243→31,330 **without cutting prefetch bytes** (23.4/20.8 GB, `w0-F8e-a.md:6,18`);
  at our 52.0% hit (`FACTS.md:14`) only 12.4% is unused, so trimming is *less* valuable here than
  where it was killed.

## 3. Dead-list check

Nearest kills, none invalidated by a changed condition with numbers:
- prefetch/prediction 05, 09, 11, 14, 36, 38, 39, 46 and 72 D30 (`FACTS.md:114`, `72…/tasks.md:30-33`);
  09 added +20% bytes for no tok/s (`README.md:13`); bounded:4 5.90 tok/s, resume 380→8,424 ms
  (`w0-F8e-a.md:17`).
- reader count, spec-piece size, `SSD_SPEC_DEPTH` 3/4, token-table prefetch (`README.md:28`,
  `w0-F8e-b.md:22-27`, `w0-F8e-a.md:22`).
- deeper lookahead chain, unconditional tree verify, free-rider branches (`FACTS.md:115-117`).
The changed condition L39 can name (arena 4464→2362 slots, hit ~70%→52%, `FACTS.md:91,14`) makes
wasted prefetch *more* visible but the sweeps nearest to it (11.46 GB) are already flat — it does not
predict a gain above spread. Per `spec.md:38-39` that is not grounds for re-proposal.

## 4. Cheapest offline test that could change the verdict (not an idea, not a path to 24.4)

1. Run the already-scripted spec 46 R0 down-sweep (`46…/implementation_notes.md:26-28`) only if the
   coordinator wants the untested `PREFETCH_LIMIT` 4/6 cell closed. First, offline on
   `69…/t3/oracle/routes.jsonl` (`FACTS.md:100-103`), attribute unused prefetch by rank position;
   if ranks 7–10 contribute <2 MB/token, kill without GPU time. Expected ceiling remains 13.2 tok/s.
2. The only genuinely missing measurement for the *big* levers is SSD busy % at 10.7 GB, explicitly
   NOT MEASURED (`FACTS.md:148-149`). The shipped `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events
   (`ExpertStore.cpp:100,3000-3006`) can capture it. If busy % is far below 100 during demand waits,
   that is evidence for the h/R lever family — but not for any L39 threshold, whose bound is +1.0 tok/s.

## Confidence

High on the zero verdict: every named threshold maps to a literature principle that is either already
implemented (arena-derived room, bounded mode, demand-first pool, derived slot margin) or already
A/B-killed, and the whole family's ceiling is 23.1 tok/s with perfect assumptions. Low only on the
precise wording of the recalled papers (no full text on disk); it does not affect the result because
the gain arithmetic uses only `FACTS.md` numbers and the kills are local measurements.
