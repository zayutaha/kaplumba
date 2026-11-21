# L08 — prefill/decode interplay — stance: integrator (read mode; no model, no build, no file outside this report)

## Integrator frame: which pairs multiply, and what the shipped stack already does

Two pieces of algebra from the committed `model/frame.py` (`FACTS.md:128-149`; I ran
`python3 model/frame.py`, outputs quoted below) decide this lens:

```
BASE check: 11.88 tok/s (model 11.88, measured 12.19)
h=1 + SSD 6.69                 20.25 tok/s
h=1 + 6.69 + -12.4%            23.12 tok/s
L08 gain h=0: 0.197 ; h=1,R=6.69: 0.415 ; h=1,R=6.69,no-prefetch: 0.543
h=0 R=4.84: f=0.301:11.88  f=0.450:14.36
h=1 R=6.69: f=0.301:20.25  f=0.450:25.74
```

1. **Overlap and the B-lens τ levers are SUBSTITUTES; overlap and L08's byte/L2 levers are COMPLEMENTS.**
   From `frame.py:13-16`, when `h=1` and SSD time dominates `G`, `wall = x·τ(1−f)/R` and
   `tok/s = 1000R/(x(1−f))` — **τ cancels exactly** (DERIVED; the `frame.py` table shows identical
   `x_needed=392` for τ=2.055/2.4/2.8 at `h=1,R=6.69,f=0.301`). So a L10/L12-style "more tokens per
   cycle" lever cannot help a fully overlapped stack, while a byte cut or a higher `f` can.
2. **The f lever is worth 2.2× more after overlap.** `f: 0.301→0.450` gives +2.48 tok/s at
   `h=0,R=4.84` but +5.49 at `h=1,R=6.69` (DERIVED from the command output above).
3. **Gap to the goal from L08's only relevant lever.** With `h=1,R=6.69` and the frame's
   −12.4% unused-prefetch cut (`x=414 MB/token`, `FACTS.md:141-142`), the page-cache-served
   fraction needed for 24.4 is **f = 0.338** vs 0.301 today (command:
   `x= 414.0 MB/tok -> f needed: 0.3377; check tps=24.40`, DERIVED). Without that byte cut it is
   f = 0.420. `f=0.301` itself is DERIVED from the flags-ON fit (`FACTS.md:24,132`), not a direct
   hit census; the achievable rise is a GUESS until 72 T10 runs (`72-sixteen-live-tests/tasks.md:41`).

**What the shipped stack does that blocks this lens:**

- **The arena half of "protect reply start" is already shipped.** Prefill claims/touches pass
  `phase == Decode` as the LRFU `vote` bit (`ExpertStore.cpp:1538,1584`), so prefill fills cast no
  vote (`SlotRecycler.cpp:106,293,330`); an unscored key has `potential = -inf` and is the first
  victim (`SlotRecycler.cpp:129-140`). The "I4 demote prefill fills" idea in `w1-L08-lite.md:21-72`
  is therefore **already in the binary** — do not promote it as new.
- **What actually breaks arena warmth is slot lending, not the replacement policy.** `sizePrefill`
  calls `store->lendSlots(...)` (`Runtime.cpp:657-690`), which shrinks each pool
  (`ExpertStore.cpp:4772-4807`) via `SlotRecycler::resize` — that evicts the **highest-indexed
  slots**, with no score test (`SlotRecycler.cpp:427-438`), and restores them free at the next
  command (`ExpertStore.cpp:4822-4831`, `Runtime.cpp:699-709`). D06 MEASURED that the lend really
  happens at 10.7 GB and that arena growth is skipped while `slotsLent()!=0`
  (`72-sixteen-live-tests/tasks.md:34-37`; `Runtime.cpp:4011-4013`). That is the hard block on
  combining L02 (grow arena) with L08: any added slots are consumed by the lend.
- **The L2 half has no phase distinction.** `expertReadsCacheable()` (`ExpertStore.cpp:392-395`)
  plus shipped `SPLASH_EXPERT_READ_CACHE=1` and `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded`
  (`~/.kaplumba/bin/splash-chat:33-36`) send **all** expert reads through the one F_RDAHEAD
  descriptor (`WeightSource.cpp:118-124,153-165`). I verified from
  `69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json` `steps[].status_delta` that prefill
  reads **10.052/9.844/10.105/11.254 GB = 41.254 GB per 4 turns** (MEASURED), ~100% of it
  read-ahead (`prefill.prefetch_read_bytes == prefetch_useful_bytes`), versus Cached Files
  3.7–3.9 GB (`FACTS.md:17`). Prefill can flush the L2 ~10× over per turn; there is no bit today
  to stop it.
- **Overlap is absent today** (`FACTS.md:133`, `o≈0`), which is why the f lever is currently worth
  only ~0.5 tok/s for +0.037 and why L08 alone looks dead. `frame.py` is uncalibrated in `h`
  (`FACTS.md:136`), so every h=1 number below is a conditional forecast, not a measurement.

---

### IDEA 1 — Phase-split the page-cache descriptor, then stack it behind full overlap

- lens / stance: L08 × C (L17/L32/L23 overlap and SSD rate) / integrator — the only L08 pair whose
  gain **multiplies** instead of adding: overlap raises the marginal tok/s of every page-cache hit
  by 2.2×, and the phase split supplies those hits without growing Cached Files.
- mechanism: `ops::MoePhase` is already the phase bit at `ExpertStore.cpp:475-477,1502`; thread it
  (or a prefill bit on `Piece`) into `ExpertStore::Impl::readPiece` (`ExpertStore.cpp:1871-1874`).
  For `phase == Prefill`, force `cacheable=false` so the read uses the existing F_NOCACHE fd
  (`WeightSource.cpp:80-96`); decode reads keep the F_RDAHEAD `cacheFile`
  (`WeightSource.cpp:118-124`). Combine with the frame's two already-scored C-lens levers
  (`h=1`, `R=6.69`, `FACTS.md:142`) and the removal of the MEASURED 80.78 GB unused prefetch
  (`FACTS.md:13`). No new cache level, no new buffer, one bit per read.
- exact because: only the kernel read hint / file descriptor changes — same offsets, same bytes,
  same staging slots, same GPU repack, same routes and same verifier. Removing never-consumed
  prefetch bytes changes no value read by the verify path; still gate behind `spec.md:75` A4's
  acceptance-rule unit test because the adaptive row chooser uses a timing cost model
  (`FACTS.md:75-76`).
- memory delta: **0 MB** footprint (one bit per read, no buffer). Cached Files should stay flat or
  fall, satisfying `spec.md:18`; no mlock, no file-backed arena.
- gain arithmetic: with `h=1, R=6.69, x=414 MB/token` (`frame.py`, command output above),
  `f=0.301 → 0.338` gives **24.40 tok/s** (DERIVED from `1000R/(x(1−f))`, `frame.py:13-16`).
  The same +0.037 f at today's `h=0,R=4.84` is only ~+0.5 tok/s (DERIVED from the f table), so
  the overlap pair multiplies the L08 lever ~2.2×. If the unused-prefetch cut is not realised,
  f must reach 0.420 — above any measured value. Without overlap at all, even `f=0.45` gives only
  14.36 tok/s (DERIVED). L08's *arena* byte cut is far smaller: oracle first-64 gap −6.9 pt
  (`w1-L08-lite.md:7-17`) → Δb 9.5 MB/token → 19.5 MB/cycle → 2.8 ms/cycle saved at `(1−f)=0.699`,
  i.e. +0.20 tok/s at h=0 and +0.42 at h=1 (DERIVED, command output). None of this reaches 24.4
  without the f + overlap pair.
- dead-list check: closest kills are "page-cache double-copy (engine already uses F_NOCACHE,
  `ExpertStore.cpp:270`)" (`README.md:30`) and D07 victim cache (`SIXTY_SHORTLIST.md:84-85`; 72 T10
  still unrun, `72/tasks.md:41`). **Changed condition:** those kill adding/duplicating a cache; this
  splits one existing fd by phase and adds no copy, and it is paired with `h=1`, which the frame
  says doubles its value. D30's null was in a binary with `f=0` and no READ_CACHE
  (`FACTS.md:135`) — the opposite configuration, so it does not kill protecting an existing L2.
- cheapest offline test: (a) already done — sum `streamed_experts.prefill.read_bytes` from
  `BASE_1/result.json` = 41.254 GB vs Cached Files 3.7–3.9 GB (`FACTS.md:17`): the flush premise
  survives. (b) **BLOCKER for R5:** `find spec/ideas-25tps -name '*slot*' -o -name '*trace*'`
  shows no saved 10.7 GB `SPLASH_EXPERT_SLOT_TRACE` with phase-tagged reads, so the *recoverable f*
  cannot be proven offline. Sabotage test for whoever runs it: force prefill reads back onto the
  cacheable fd and confirm the mincore overlap census drops below 300 MB (the 72 T10 kill gate).
- confidence: **low-med** — exact and nearly free, and the algebra crosses the GO line, but both
  required conditions (`f` actually rises ≥0.037 without growing Cached Files; `h→1` with `R=6.69`) are
  unmeasured and `h` is explicitly uncalibrated (`FACTS.md:136`).

### IDEA 2 (REJECT) — Protect the arena at reply start by growing/pinning it (L08 × L02)

- lens / stance: L08 × A/L02 (memory reshuffle into the arena) / integrator — the tempting arena-side
  pair; killed by source and by the dead list.
- mechanism: would pin decode-hot keys during `sizePrefill`'s `lendSlots` (`Runtime.cpp:668-695`) or
  seed the restored slots from a larger arena; the only movable MB are drafter codebook int8
  (−125 MB, sampled exactness unproven) and state staging (−119 MB, feature loss)
  (`FACTS.md:61-62`), i.e. +~122 slots at 2.006 MiB/slot.
- exact because: residency changes no weight or route; exactness is not the problem.
- memory delta: 0 MB only if both movable parts are taken, which violates the exactness/no-feature-
  loss rule; otherwise positive and over budget.
- gain arithmetic: oracle close of the measured first-64 gap is +0.20 tok/s at h=0 / +0.42 at h=1
  (DERIVED, IDEA 1 arithmetic), and arena turnover is 2.6 cycles vs ~167 cycles/turn
  (`w1-L08-cont.md:25-27`), ≤0.6% of turn bytes. More decisively, prefill loads **already** cast no
  LRFU vote (`ExpertStore.cpp:1584`; `SlotRecycler.cpp:293,330`), and the lend drops slots by
  **index** (`SlotRecycler.cpp:431-434`), so a score-based pin cannot help; while lent, growth is
  skipped (`Runtime.cpp:4011-4013`).
- dead-list check: D23 `+0.39 tok/s` inside spread and "grow→shrinks each turn" (`72/tasks.md:17-19`),
  D06 "lend inert / smaller plan makes prefill lend MORE" (`72/tasks.md:34-37`), P23 protect-decode
  (`SIXTY_SHORTLIST.md:130`), static pinning starvation (`w0-F8e-b.md:43`), replacement-policy swaps
  LRU 11.21 / ARC 10.45 / LRFU32 12.31 (`w0-F8c-c.md:34,43`). No changed condition — straight
  re-proposal, with the extra source fact that the protection is already present.
- cheapest offline test: no new script needed — `SlotRecycler.cpp:427-438` proves the lend ignores
  LRFU scores, and `72/tasks.md:34-37` proves the lend is live at 10.7 GB.
- confidence: **high (kill)**.

### IDEA 3 (REJECT) — Pair L08 with more verify rows on a warm cache (L08 × L10)

- lens / stance: L08 × B/L10 (multi-candidate verify) / integrator — the pair people will expect to
  multiply ("warm experts make extra rows cheap"); it cannot.
- mechanism: raise sampled rows when reply-start hit is high, on the theory that L08's protected
  set makes the expert union cheap.
- exact because: multi-candidate verify is allowed by `spec.md:20` and exact under the shipped
  residual-resampling rule (`FACTS.md:77-79`) — but exactness is not the limiting issue.
- memory delta: 0 MB (rows are transient), but the read working set grows.
- gain arithmetic: at h=0, going 2.28→7.97 rows moved 14.63→9.02 tok/s and 112→237 ms/cycle
  (`FACTS.md:28-29`), a ~125 ms/cycle penalty; L08's entire oracle byte saving is 19.5 MB/cycle =
  2.8 ms/cycle at `(1−f)=0.699` — 45× smaller. At h=1, τ cancels out of `tok/s` entirely
  (`frame.py:13-16`), so the τ gain the extra rows buy is worth exactly zero there. There is no
  regime where the pair multiplies.
- dead-list check: verify-width sweep, unconditional tree verify and free-rider branches are all
  killed (`FACTS.md:119,122`; `w0-F8e-c.md:28`); `FACTS.md:27` notes D23's τ rise explained its null.
  Changed condition claimed (warm cache) is quantified above and is too small to invert the sign.
- cheapest offline test: `model/frame.py` τ sensitivity table (`τ=2.055/2.4/2.8` → identical
  `x_needed=392` at h=1) plus the `FACTS.md:28-29` live width sweep; no new script.
- confidence: **high (kill)**.

## Handover note for the coordinator (R6/R7)

The best stack I can justify from saved data is `h=1, R=6.69, −12.4% unused prefetch, L08 arena
oracle` → **23.66 tok/s** (`frame.py` command output), still below the 24.4 GO gate. The only thing
that closes the remaining gap without a rule-bend is raising the page-cache-served fraction f by
≥0.037 (IDEA 1), and **that number cannot be proven offline with the traces on disk** — it needs
the unrun D07 mincore census (`72/tasks.md:41`). Treat IDEA 1 as a conditional stack lever, not a
verified stage, until R5 produces that measurement.
