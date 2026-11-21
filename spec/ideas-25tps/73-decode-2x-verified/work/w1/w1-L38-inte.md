# L38 — engine archaeology, integrator stance (hy4 `w1-L38-inte`)

Short verdict first: the flag space has already been mined. An independent config audit found
"every flag-only win >=3% is already deployed ... Best untested flag is `SPLASH_EXPERT_TOKEN_TABLE=3`
at +2.9% (≈+0.35 tok/s) ... No untested knob has a prior measured >=1 tok/s gain"
(`spec/ideas-25tps/69-ten-gb-no-loss/research-agents/implementation_notes.md:11-14`); that one exception was
then tested at the 10.7 GB config and rejected (11.91 vs 12.19 tok/s, `/Users/zayaantaha/.kaplumba/bin/splash-chat:41`).
The other obvious archaeology candidates are all on the dead list: packed merge (`FACTS.md:115`,
F8c-a:55), spec/demand piece bytes (F8e-c:173-175), `SPLASH_MOE_TILE=nm` (F8c-c:45), deeper lookahead
chain and reader/limit tuning (`FACTS.md:114-121`). So L38 contributes **no new speed switch**; its value is
(1) the off-by-default *instrumentation* that can close the unmeasured overlap ledger, and (2) the fact that
a shipped *speed* flag (`READ_CACHE`) changes the economics of every bytes idea. Both are combinations.

### IDEA 1 — Pair the two off-by-default trace flags to unlock the frame's `h` lever
- lens / stance: L38 (archaeology) × F Frame (L33/L32), integrator pair.
- mechanism: `SPLASH_EXPERT_SLOT_TRACE` (off by default, `runtime/model/ExpertStore.cpp:100`) already emits
  `read_start`/`read_finish` with `bytes`, `speculative`, and `timestamp_ns` (`ExpertStore.cpp:115,1882,1931`).
  Pair it with `SPLASH_GPU_OP_TIMES` (off by default, `runtime/metal/MetalBackend.mm:1427`) and
  `SPLASH_EXPERT_SERVICE_TIMING` (off by default, `runtime/model/ExpertServiceTiming.hpp:16`). This gives
  the first per-cycle 10.7 GB ledger: SSD busy %, expert-read intervals vs GPU kernel intervals, hence the
  overlap `h` that FACTS says is not calibrated (`FACTS.md:136-149`). No code change, only env flags on one
  run of the existing binary, then offline parse of the bounded trace (`*_LIMIT_BYTES`).
- exact because: instrumentation only; no kernel, schedule, or data change, so tokens and sampling distribution
  are untouched. Traces are bounded by `SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES` (`ExpertStore.cpp:103-104`).
- memory delta: 0 MB steady (bounded trace buffers, written to file; no Metal buffer growth).
- gain arithmetic: 0 tok/s direct. It is the gate on a conditional stack, all DERIVED from `FACTS.md:131-145`:
  today 12.19; hide all fixed time (`h=1`) → 14.7; `h=1` + SSD at 6.69 → 20.3; that plus the −12.4%
  unused-prefetch cut → 23.1. Belady alone → 19.0. If the trace shows `h≈0` (frame assumes overlap o≈0 today,
  `FACTS.md:133`), then no combination of bytes ideas can reach 24.4 without it; if the shipped overlap flags
  (`SPLASH_EXPERT_EXECUTION=overlap`, `EARLY_AHEAD=1`, `DEFER_AHEAD_WAIT=1` — `splash-chat:26,30,32`) already
  deliver most of `h`, the h-lever forecast must be cut and the plan must lean on bytes instead.
- dead-list check: nearest is "missing-33ms" / `70 T1/T8` (`FACTS.md:48`, `README.md:24`) and "dispatch fusion
  0.041 ms/cycle (70 T16)" (`FACTS.md:119`). Both were 15 GB / tg4 accounting, and the 10.7 GB per-cycle
  ledger is explicitly NOT FOUND (`FACTS.md:48`) and SSD busy % at 10.7 GB is NOT MEASURED (`FACTS.md:149`).
  Changed condition: the frame now makes `h` the largest uncalibrated lever, so the missing measurement is
  the critical unknown rather than a nice-to-have.
- cheapest offline test: no pure-offline test exists (no 10.7 GB slot trace on disk — NOT FOUND). Cheapest is
  one instrumented run in the implementation phase, then a parser that computes `busy = Σ(finish−start)/wall`
  and an overlap histogram from `timestamp_ns`. Sabotage: shift one `read_finish` timestamp by +10 ms and
  confirm the parser's busy % / overlap changes.
- confidence: high that it is cheap and necessary; med that it changes the forecast by more than the ±5%
  model band.

### IDEA 2 — Pair the shipped page-cache flag with replacement, not with more prefetch
- lens / stance: L38 (archaeology) × L01/L02/L04 (bytes), integrator pair.
- mechanism: the archaeology result above says no flag-only change can supply the missing tok/s, so the
  remaining levers are bytes. The one archaeology fact that changes their arithmetic is that
  `SPLASH_EXPERT_READ_CACHE=1` + `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded` (`splash-chat:35`) makes the
  OS page cache a de-facto L2: `f = 0.301` and a measured +1.72 tok/s at identical footprint (`FACTS.md:88`),
  with Cached Files already 3.7–3.9 GB (`FACTS.md:17`). Consequence for the pair: a "miss" in the 2362-slot
  arena is often a cheap page-cache hit, so (a) replacement should spend RAM on experts the page cache does
  *not* hold, and (b) prefetch volume should not be raised — the 12.4% unused prefetch (`FACTS.md:13`) is
  partly free already. Combine L01's better replacement with L04's fewer bytes per miss; keep
  `PREFETCH_LIMIT=10` (`splash-chat:30`) unchanged. Critically, `routes.jsonl` records arena slot or kNoSlot
  only (`FACTS.md:101-102`); page-cache residency is NOT FOUND in that schema, so today's offline policy sims
  (`FACTS.md:90-98`) cannot see `f` and systematically misprice misses. Extend them with a residency signal
  from IDEA 1's trace.
- exact because: replacement changes only which experts are resident; the page cache is transparent; no
  quantisation, format, candidate, or sampling change.
- memory delta: 0 MB arena; Cached Files must stay ≤3.9 GB and wired memory must not rise (user gate,
  `spec.md:31-32`). No mlock / file-backed arena.
- gain arithmetic: `f=0.301` already contributes +1.72 tok/s (`FACTS.md:88`); Belady @2362 = 74.2% hit and
  ≈19.0 tok/s alone (`FACTS.md:36-38,143`); the IDEA-1 stack with `h=1`, R=6.69 and waste cut = 23.1
  (`FACTS.md:142`). The interaction of better replacement with `f` is unmeasured — that is precisely the
  1.3 tok/s gap to 24.4 that no off flag fills. All DERIVED; do not add the numbers linearly.
  What the shipped stack blocks: READ_CACHE's page cache cannot grow (memory gate), so `f` is capped near
  0.30; and its hits are invisible in the offline trace, so a policy tuned on `routes.jsonl` alone will
  over-value arena hits and under-value page-cache-served misses.
- dead-list check: closest are "replacement LRFU/frequency/hot-pin/layer-aware, Hawkeye +0.5 pt,
  horizon-limited Belady = LRU" (`FACTS.md:114-115`) and "prefetch limit changes" (F8e-a:17, F8c-a:57).
  Changed condition: those sims ran at 2362 slots **without** the page-cache L2 term in the cost model; the
  READ_CACHE flag was only deployed in the shipped binary (`splash-chat:35`) and the new 10.7 GB `routes.jsonl`
  plus slot trace give a dataset those runs did not have. This is a pairing/measurement proposal, not a
  re-proposal of a causal policy.
- cheapest offline test: extend the existing 2362-slot simulator over `routes.jsonl` with a per-expert
  page-cache-residency mask derived from IDEA 1's `read_start` events (a page-cache hit is a read whose
  `bytes` were served with no physical SSD interval). Sabotage: set the mask to all-zero (`f=0`) and confirm
  the predicted hit-value ranking and tok/s change by >1 tok/s; otherwise the test cannot detect the effect.
- confidence: med — the arithmetic is sound, but per-expert page-cache stability and the size of the `f`×replacement
  interaction are unproven.
