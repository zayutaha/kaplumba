# L08 contrarian — prefill/decode interplay (no files changed, no model run)

## Frame attack (read this before the records)

**What must be true for L08 to matter:** the decode metric must include prefill time, or prefill must leave a
state deficit that survives a material fraction of decode cycles.

1. **Prefill time is excluded by construction.** `69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json`:
   turn tgs = completion/(wall−ttft); MEASURED ttft 3.028/2.732/2.928/3.166 s, wall 34.52/34.07/20.34/36.30 s →
   384/(34.52−3.028)=12.17 ≈ reported 12.16. So P10/P12/P29-style TTFT wins (SIXTY_SHORTLIST.md:21-33) cannot
   move the 12.19→24.4 decode number at all. They are a different prize.
2. **Prefill bytes are outside the headline bytes/token.** MEASURED from the same `steps[].status_delta`:
   `streamed_experts.prefill.read_bytes` = 10.052/9.844/10.105/11.254 GB per turn = **41.254 GB total**; the
   decode counter sums to 650.761 GB, which is exactly FACTS.md:13's 650.76 GB, i.e. the 472.6 MB/token and the
   speed model (FACTS.md:128-131) count decode reads only. Prefill is 6.3% of decode bytes **DERIVED** and never
   enters the model.
3. **Counterintuitive fact nobody priced:** prefill reads ~10 GB of experts even for a 37-token prompt, and
   `prefill.prefetch_useful_bytes == prefill.prefetch_read_bytes` on all 4 turns (100% useful read-ahead);
   prefill hit_rate ≈ 0.002/0.022/0.011/0.002 (MEASURED, same source). So every turn flushes ~10 GB — **2.5–3×
   the entire 3.7–3.9 GB Cached Files** (FACTS.md:17) — through the same cacheable fd (FACTS.md:87;
   `ExpertStore.cpp:386-394`, `WeightSource.cpp:153-165` with unbounded SELECTIVE_CACHE). The L2 is therefore
   refilled from scratch at each reply start. This is the one genuine L08 state effect.
4. **Which FACTS number kills the lens as a 2x lever:** FACTS.md:92 — 2064 distinct pairs/cycle vs 2362 arena
   slots. I recomputed from `routes.jsonl` (streamed, 592 cycles): mean **2128.3** distinct (block,expert) pairs
   per cycle, consecutive-cycle overlap 0.574 → ~906 new pairs/cycle, so the whole 2362-slot arena is replaced
   in **2.6 cycles DERIVED**. With ~167 decode cycles/turn, a prefill-induced deficit is ≤1.8% of cycles; even
   a fully cold first cycle adds ~4.1 GB (2128×2.405 MB − 0.971 GB) against ~162 GB/turn, ≈2.5%/turn, ≈0.6%
   overall. The whole page-cache benefit is +1.72 tok/s (FACTS.md:88) vs the +12.21 needed = **14% DERIVED**.

Conclusion: L08 cannot reach 24.4. It can at best contribute a ~1 tok/s stackable sliver. Below are the one
surviving angle and the two obvious proposals pre-killed.

---

### IDEA 1 — tag prefill expert reads non-cacheable so they stop evicting decode's L2

- lens / stance: L08 / contrarian — accepts the frame's f=0.301 lever but asks where those pages go; the frame
  treats f as a steady-state gift and never prices the ~10 GB/turn of prefill traffic through the same fd.
- mechanism: `ExpertStore::Impl::readPiece` (`wt-59-t4i/runtime/model/ExpertStore.cpp:1872-1874`) chooses
  `cacheable = !speculative || expertReadsCacheable()` with **no phase flag**. Thread a prefill/decode phase bit
  from the runtime's prefill command (Runtime.cpp `sizePrefill`/`ensurePrefillArena`, lines 657/712) into `Piece`;
  for prefill reads force `cacheable=false`, so they use the F_NOCACHE descriptor opened at
  `WeightSource.cpp:84-96` while decode reads keep the F_RDAHEAD cacheable descriptor. Two fds already exist;
  no memory structure or read order changes.
- exact because: only the kernel read hint/file descriptor differs — same offsets, same bytes, same staging
  order and GPU repack. Data-path-proof exact; no sampling or routing is touched.
- memory delta: 0 MB footprint; Cached Files should stay flat or fall (prefill pages no longer displace decode
  pages). Satisfies the "Cached Files must not rise" rule (spec.md:18).
- gain arithmetic: FACTS.md:128-131 `wall_cycle = G + B(1−f)/R`, B=0.971 GB/cycle, R=4.84 GB/s → each +0.01 of
  f is worth 0.971×0.01/4.84 = 2.0 ms/cycle ≈ 1.0 ms/token. The **entire** measured READ_CACHE effect is
  +1.72 tok/s (FACTS.md:88) ≈ 13.7 ms/token ≈ 28 ms/cycle; preventing prefill pollution can recover at most that
  (and D07's 7.25% page-cache hit figure, SIXTY_SHORTLIST.md:85, suggests far less). Upper bound
  12.19→≈13.9 tok/s **DERIVED**; 24.4 requires f≈0.75, i.e. +0.45 over today's 0.301 — 3× the whole observed
  effect. Cannot close the gap.
- dead-list check: nearest kills are "page-cache double-copy (engine already uses F_NOCACHE,
  ExpertStore.cpp:270)" (ideas-25tps/README.md:30) and D07 victim cache (SIXTY_SHORTLIST.md:84-85; 72 T10
  unrun). Changed condition: those kill duplicate caching / F_RDADVISE-on-eviction, not a *phase split*; and the
  10.7 GB shipped config newly enables READ_CACHE=1 + SELECTIVE_CACHE unbounded (FACTS.md:10), which is what
  makes prefill's 41.25 GB able to flush the L2. D07's 7.25%/−7% result is the strongest counter-evidence.
- cheapest offline test: no model. Replay BASE slot trace (FACTS.md:149) and count prefill-tagged `read_start`
  bytes vs Cached Files; cheap kill if prefill bytes < Cached Files — it is 2.5–3× larger, so it survives. The
  decisive f-recovery number needs a live ABAB (forbidden in planning), so this cannot be promoted to a
  forecastable stage.
- confidence: **low** — mechanism is sound and exact, but ceiling ≈ +1.7 tok/s and the D07 evidence says the
  realised share may be near zero.

### IDEA 2 (REJECT) — preserve the arena's warm state across the prefill boundary

- lens / stance: L08 / contrarian — kills the intuition that "prefill evicts useful experts, so protect/refill
  them at reply start."
- mechanism: would pin decode-hot slots during `sizePrefill`'s `lendSlots` (Runtime.cpp:668-695) or restore a
  saved slot table in `restoreLentSlots()` (lines 699-709).
- exact because: pinning/restore does not change routes or weights; exactness is not the problem.
- memory delta: 0 MB, but steals slots from prefill scratch and risks a footprint rise.
- gain arithmetic: FACTS.md:92 + my `routes.jsonl` recompute (2128.3 pairs/cycle, 0.574 overlap → 906 new
  pairs/cycle) → full arena turnover in 2.6 cycles **DERIVED**; 2.6/167 ≈ 1.6% of a turn's cycles, ≤0.6% of
  total decode bytes. Also D23 measured "cache grow→shrinks each turn (benefit never sustains)"
  (72 T04/tasks.md:17-19) and D06 showed the lend is inert when `slotsLent()!=0`
  (72 T08/tasks.md:34-37; Runtime.cpp:4011-4012).
- dead-list check: P23 "protect-decode measured dead" (SIXTY_SHORTLIST.md:130), 72 D23+D06, README.md:18
  "idle-turn-prefill / hot pins lose 7.5 pt". No changed condition — this is a straight re-proposal.
- cheapest offline test: already done — the reuse-distance/turnover arithmetic above; no script needed.
- confidence: **high (kill)**.

### IDEA 3 (REJECT) — use prefill's spare SSD time to seed first-decode-cycle read-ahead

- lens / stance: L08 / contrarian — attacks "overlap is free because prefill runs at only ~3.5 GB/s."
- mechanism: at prefill's tail, take the drafter's top first-token candidates, route layer 0, and enqueue their
  expert reads ahead of decode (the `prefillPool` in `SparseRowStore.cpp:176` is a distinct reader pool).
- exact because: speculative prefetch never changes accepted tokens; safe on exactness.
- memory delta: needs extra staging places; 0 net only if borrowed, and risks Cached Files growth.
- gain arithmetic: 41.254 GB prefill over 11.854 s TTFT = 3.48 GB/s **DERIVED**, below the 6.69 GB/s ceiling
  (FACTS.md:86), so bandwidth looks spare. But FACTS.md:133 **"overlap o≈0 today: fixed work does NOT overlap
  SSD reads"** — the reads still land inside the same serialized command stream, so this moves bytes, it does
  not remove them. Best case hides 1–2 of ~167 cycles/turn ≈ 1%; need −59% ms/token.
- dead-list check: 72 D30 "prefetch works mechanically, hit +5pp, tok/s flat" (tasks.md:30-33), plus
  README.md:8/13/15 (05, 09, 11) and FACTS.md:114 "prefetch/prediction killed". Changed condition claimed
  (prefill idle bandwidth) is refuted by the serial-command/o≈0 fact.
- cheapest offline test: count `read_start` events during prefill and check GPU/SSD concurrency in the slot
  trace (FACTS.md:149); if prefill's pool is already issuing read-ahead (`prefetch_read_bytes ≈ read_bytes`,
  MEASURED, 100% useful), there is no spare mechanism to add.
- confidence: **high (kill)**.
