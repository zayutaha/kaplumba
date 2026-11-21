# L17 (contrarian) — SSD idle-gap anatomy at 10.7 GB

## FRAME ATTACK (answers the three stance questions first)

**What must be true for L17 to reach 24.4:** the frame (`model/frame.py:12-16`) needs BOTH a
large `h` (fixed GPU+host work hidden under SSD reads) AND a higher effective `R`. From BASE
(`G=32.73 ms, R=4.84, f=0.301, τ=2.055, x=472.6`, FACTS §Frame), L17-alone max is
`h=1, R=6.69 → 20.25 tok/s`; with the −12.4% unused-prefetch cut → `23.1` (FACTS §Frame).
**Neither reaches 24.4.** I re-ran `model/frame.py` (pure analysis, no model):
`h=1+R=6.69 = 20.25`; `BASE = 11.88` (model; measured 12.19).

**The number that makes it impossible:** with Belady-class bytes (254 MB/token, FACTS
§What 2x requires) the required `h` at today's `R=4.84` is **0.75** (24.5 ms of G hidden);
at `R=6.69` it falls to **0.10**. I computed the thresholds with the adopted model:

```
R=4.84: min h = 0.75 -> 24.61      R=5.5: min h = 0.50 -> 24.86
R=6.0 : min h = 0.30 -> 24.56      R=6.69: min h = 0.10 -> 24.48
```
[DERIVED; `python3 -c 'from frame import tps'` over `model/frame.py:12-16`, x=253.8]

Today `o≈0` (FACTS §Frame: "Overlap o ≈ 0 today"). Every measured additional overlap attempt
has a ceiling of **1–3 ms/cycle**, i.e. `h≈0.03–0.09`: 41 h1 2.0 ms (`w0-F8a-a.md:41`),
61 monolithic command buffer ~1.5 ms with the 5.73 ms estimate WITHDRAWN (`w0-F8b-a.md:39`),
finalize→submit 2.28 ms (`w0-F8b-a.md:38`), 60 Idea 3 GUESS 3–5 ms (`w0-F8b-a.md:37`),
26-h2 "overlap vs full execution" FLAT @15 GB (`w0-F8a-a.md:79`). The 15 GB T2 trace measured
disk busy 92% of the 80.5 ms demand window → only **5.5 ms idle/cycle** (`w0-F8b-a.md:36`).
Also structural: GPU→router→read→GPU is serial; the only exact lookahead is 1-layer,
resident-only partial output (`ExpertLookahead.hpp:3-8`; FACTS §Verify mechanics). So
**h≥0.75 is not reachable by scheduling tweaks**; L17 alone is dead for 24.4.

**The angle everyone missed (measured, at the exact target config, uncited by any dead
report):** the BASE 10.7 GB log prints
`[lookahead] used=32746 late=26 wait=166.4 us/use ... unused=81102.2 MB`
(`spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/server.log:30`, also recorded
as MEASURED in `w0-F1-a.md:68` but never converted to ms/cycle). 32,772 calls / 670 decode
cycles (FACTS §Baseline) = 48.9 calls/cycle × 166.4 µs = **≈8.1 ms/cycle of volatile polling**
in `ExpertStore.cpp:2362-2375`, before the next block's read-ahead is submitted
(`ExpertStore.cpp:2391-2408`). That is **25% of G=32.7 ms** and the largest idle-gap number
on disk at 10.7 GB. @15 GB the same figure was 94.0 µs/use (`w0-F9-b.log:2138`) → **+77% at
10.7 GB** [DERIVED]. W0 F1 captured the number; no dead-list report cites it, and the killed
"spin removal" was a *different* flag (`SPLASH_EXPERT_DECODE_HOST_STEP_GPU`,
`26-haiku-idea-sweep/out/h2-host-gpu.md:74-75`), not `SPLASH_LOOKAHEAD_WAIT_US`.
Caution: this wait buys prefetch quality (code comment `ExpertStore.cpp:2358-2360`: waiting
cuts reads ~70 MB/token and runs ~8% faster), so it cannot simply be set to 0.

---

### IDEA A — Wake, don't spin: make the measured 8.1 ms/cycle lookahead stall an h lever

- lens / stance: L17 / contrarian (attack the frame: the "idle gap" is a measured poll, not a missing read).
- mechanism: In `ExpertStore::Impl::lookaheadRanked` (`ExpertStore.cpp:2350-2387`) the host busy-polls
  volatile `routes[]`/`weights[]` sentinels for up to `SPLASH_LOOKAHEAD_WAIT_US` (default 1,000,000 µs
  at `:2361`, not in the shipped env). Replace with (a) an MTLSharedEvent/semaphore signalled by the
  route kernel so the host wakes exactly when the next block's partial routes land, and (b) move that
  route write to the earliest legal point in the previous block's GPU command buffer (`ExpertStore.cpp:3417-3436`
  writes slot `index+1`). Keep waiting for the real routes — never fall back early to `predictedExperts`.
  This changes *when* prefetch is submitted, not what is read.
- exact because: route values, the expert union per layer, and the demand fallback are unchanged;
  output depends on expert values, not on prefetch arrival time. No quantisation/format/top-k change.
- memory delta: ~0 MB (one event object; `SPLASH_EXPERT_SLOT_TRACE` untouched). Total stays ≤10.7 GB.
- gain arithmetic: removing all 8.1 ms/cycle → cycle 168.2→160.1 ms → 1000×2.055/160.1 =
  **12.84 tok/s (+5.3%)** [DERIVED from FACTS τ and cycle]. Frame-equivalent `h = 8.1/32.7 = 0.25`
  [DERIVED]. This is **below the 0.75 needed at R=4.84** but **above the 0.10 needed at R=6.69**
  (thresholds computed above). So this is an *enabler* that only converts to ≥24.4 if L32 lands
  R≈6.69 and L01 lands Belady bytes; alone it is capped at ~12.8 tok/s.
- dead-list check: closest = NQ5b GPU-side MTLSharedEvent waits (`w0-F8a-a.md:57`, PARTIAL, no result),
  reopened with a MEASURED 8.1 ms/cycle target at the shipped config. 26-h2 "spin removal"
  (`w0-F8a-a.md:80`) killed `SPLASH_EXPERT_DECODE_HOST_STEP_GPU`, a different mechanism. Real kill
  risk: 36 early-submit ceiling 8.22 ms became −0.5% in 39 (`w0-F8a-a.md:94,101`) and 38 precise
  prefetch was −3.2% (`w0-F8a-c.md:50`). Changed condition with numbers: those were @15 GB where
  the read window was ~50 ms and prefetch had slack; @10.7 GB the wait is +77% (94→166 µs) and
  reads are ~140 ms/cycle (`0.301` cache fraction, `B=971 MB/cycle`, `R=4.84`, FACTS §Frame).
- cheapest offline test: arithmetic already done from `BASE_1/server.log:30` (above); `late=26/32772`
  proves the wait is paid on 99.9% of calls. Slack test needs read_start timestamps — no SLOT_TRACE
  at 10.7 GB exists on disk (NOT FOUND), so this is an implementation-phase gate. KILL if prefetches
  have >8 ms slack at the decision point, or if `SPLASH_LOOKAHEAD_WAIT_US=0` A/B is flat/negative.
- confidence: **low-med** — stall is MEASURED and 25% of G, but 36/39 show earlier submission was
  flat @15 GB and the wait demonstrably buys prefetch quality.

### IDEA B — Measure the real h before any plan assumes it (anatomy gate)

- lens / stance: L17 / contrarian (the spec's biggest lever family rests on an unmeasured number).
- mechanism: Use the shipped `SPLASH_EXPERT_SLOT_TRACE` (`ExpertStore.cpp:100`, `read_start`/`read_finish`
  events at `:1882`/`:1931`) at the 10.7 GB config. Parse offline: (1) fraction of wall with ≥1 read
  in flight (busy%); (2) gap distribution between `read_finish` and the next `read_start`, split by
  whether the lookahead routes were ready (`lookaheadReport`, `:2411-2424`); (3) what fraction of the
  32.7 ms fixed work falls inside in-flight-read windows → the realisable `h`.
- exact because: measurement only; no code path or output changes.
- memory delta: trace file on disk only, 0 MB resident. Total stays ≤10.7 GB.
- gain arithmetic: no speed claim. It *decides* the plan: if `h_realised ≤0.25` at R=4.84, no
  byte-cut path reaches 24.4 without R≈6.69; if R=6.69 and `h_realised ≥0.10`, Belady bytes suffice
  (thresholds computed above). FACTS §Frame explicitly says "SSD busy % at 10.7 GB is NOT measured"
  and names this trace as the way to get it; R1 also lists SSD busy % as required.
- dead-list check: closest = 60 Idea 2 T2 trace "disk busy 92% → 5.5 ms idle/cycle"
  (`w0-F8b-a.md:36`, @15 GB). Changed condition: 10.7 GB has never been measured (FACTS §Frame),
  and its read window is ~140 ms/cycle vs ~50 ms @15 GB [DERIVED], so the 5.5 ms figure cannot transfer.
- cheapest offline test: the trace parse itself. No 10.7 GB SLOT_TRACE on disk (NOT FOUND), and the
  planning phase may not load the model — so this is the first implementation-phase instrumented run,
  not a planning-phase proof. A parser can be written and sabotage-tested against a synthetic trace now.
- confidence: **high** as a prerequisite, **zero** direct tok/s.

**Verdict for L17:** no L17-only path reaches 24.4 (max 20.3, or 23.1 with the waste cut). Its real
value is conditional: it supplies the `h≈0.10–0.25` that, paired with L32's SSD rate and L01's byte
cuts, clears 24.4. Without those partners L17 should be dropped rather than funded.
