# L31 — read size / alignment / merging adjacent reads — stance: integrator

Read: `FACTS.md`, `LENSES.md`, `WORKER-RULES.md`, `spec.md`, the two sibling L31 reports
(`w1-L31-arch.md`, `w1-L31-phys.md`), read-only engine source in `wt-59-t4i`, the shipped launcher, the
dead-list W0 reports, `70/SHORTLIST.md`, `splash-sampled-tgs/evidence/merge-seq-ab.md`, and the shipped
`experts.idx` (summary only). No model, no build, no writes outside this report.

## What today's shipped stack does that blocks this lens

1. **Per-projection page padding in the packed file.** I parsed
   `~/.kaplumba/models/splash-iq3-packed/experts.idx` (73,728 entries, read-only summary): native bytes sum
   **50,292,326,400 B (50.29 GB, MEASURED)**; every projected destination starts 16 KiB-aligned, so each
   projection is followed by a gap of **512–15,872 B = 16 KiB − (native mod 16 KiB)**, totalling
   **0.86 GB (1.7%, MEASURED)** of the 51.15 GB span (FACTS.md:70). `planPackedReads` therefore has to
   gather 5 iovecs (3 data + 2 gaps, `PackedMerge.hpp:60-82`), which is the implementation that measured
   **1,588 MB/s = 0.73× slower** than one contiguous `preadv` at 3,270 MB/s (`70/SHORTLIST.md:87-91`).
   The shipped launcher never sets `SPLASH_PACKED_MERGE` (`splash-chat:25-45`), so today 3 separate
   ~0.7 MB page-aligned preads per missing expert are issued (`ExpertStore.cpp:1752-1777,1889-1911`).
2. **Dual descriptors freeze the cache granularity.** `SPLASH_WEIGHT_NOCACHE=1` plus
   `SPLASH_EXPERT_READ_CACHE=1`, `SELECTIVE_CACHE=unbounded` (`splash-chat:26,35`) open an F_NOCACHE fd and
   a separate F_RDAHEAD fd (`WeightSource.cpp:82-127,153-194`); reads must start/end on 16 KiB pages to
   stay on the direct path (`ExpertStore.cpp:295-301`). Any read-size change that breaks page alignment
   silently moves traffic off the 9.3 GB/s path. This is part of why merged A/B raised MB/tok
   **277 → 317 (+14%, MEASURED, `merge-seq-ab.md:5`)** even though the file padding alone is only 1.7%.
3. **The scheduler is thread-bound, not byte-bound.** 128 MiB budget / 64 MiB demand reserve
   (`RuntimeResources.mm:734-744`) is far above 8 readers × 0.7 MB in flight, and demand-first +
   deadline + FIFO is already shipped (`SsdReaders.cpp:599-617`). Making reads *bigger* cannot raise
   in-flight bytes here; L32 owns the parallelism lever. L31's only live variable is therefore the
   transport of a fixed byte set.

Both sibling stances ended at zero surviving ideas (arch: killed on the +14% byte penalty; phys:
realisable bound ≈ +1%, 12.3 tok/s). I concur on the standalone lens. I add one **pairing** they did not
evaluate together: each of the two measured kill causes is removed by a *different* change, and only the
combination turns two null/negative changes into a positive one.

### IDEA gapless file + one contiguous preadv + repack-side deinterleave (a three-way product)

- **lens / stance:** L31 / integrator, paired with L30 (disk layout) and L25 (GPU repack kernel).
- **mechanism:** (a) Rebuild `splash-iq3-packed/experts.bin` with gate/up/down **back-to-back at native
  byte length**, page-aligning only the start/end of each whole batch (one layer's grouped run), not each
  projection. (b) With `SPLASH_PACKED_MERGE=1`, issue **one contiguous preadv** per expert/batch instead
  of the 5-iovec gather at `ExpertStore.cpp:1889-1907` — because gaps are now zero, `planPackedReads`
  reports `merged=true` with zero gap bytes. (c) Change the existing MoE repack kernel's source offsets
  to deinterleave the three projections into today's three staging destinations, preserving the fixed
  combine order. All three changes are required: gapless alone leaves 3 preads (no gain); contiguous
  read on the padded file keeps the +14% bytes (measured loss); either without deinterleave cannot fill
  staging. This is specific to the *pairing*: spec 70 killed the gather **implementation** (1,588 MB/s)
  and explicitly said *"a repack alone is not a win; a new gather/deinterleave strategy must be designed
  and measured"* (`70/SHORTLIST.md:89-92`).
- **exact because:** the identical native projection bytes land in the same staging places in the same
  combine order; only the disk addresses, the syscall count and the transport change. No quantisation,
  route, acceptance rule or sampling change. Independent live evidence: merge arms A vs B produced
  identical output hashes in both reps (`merge-seq-ab.md:6,10`). The gapless rebuild changes only file
  padding, which no kernel reads.
- **memory delta:** 0 MB. No new buffers — a single contiguous span reuses the existing per-run tail
  slack (`ExpertStore.cpp:1890-1905`), the repack kernel already exists, and the rebuilt `.bin` is on
  SSD. Total stays ≤10.7 GB.
- **gain arithmetic:** BASE = 472.6 MB/token, τ = 2.055 → B = 971 MB/cycle (FACTS.md:14-15); frame
  `G = 32.73 ms`, `R = 4.84 GB/s`, `f = 0.301` (FACTS.md:131-133).
  - Merge alone, padded file: +14% bytes → 540 MB/token → `14.76 + 0.142×540` = **91.3 ms/token →
    10.95 tok/s** (DERIVED from FACTS.md:24 slope/intercept; live A/B was worse, 8.72,
    `merge-seq-ab.md:5`).
  - Gapless file alone: read count and bytes unchanged → **12.19 tok/s** (no gain).
  - Both together: bytes stay ≈472.6 MB/token; the contiguous preadv is 3,270 vs 2,163 MB/s
    (1.51×, MEASURED `70/SHORTLIST.md:89`). Capping effective R at the measured SSD ceiling 6.69 GB/s
    (FACTS.md:86): `32.73 + 0.971×0.699/6.69` = 134.2 ms/cycle → **15.3 tok/s** (FACTS.md:140,
    DERIVED). That is the *upper bound of the whole SSD-rate lever*, not a forecast; the realistic L31
    bound remains **≈12.3 tok/s (+1%)** (sibling phys report:38). Either way this cannot reach 24.4.
  - The multiplication is in the sign change: 12.19 + (−14% bytes) → 10.95, and +0 MB → 12.19, but
    both → up to 15.3. It is a small multiplier on the byte set, not a 2× lever.
- **dead-list check:** closest = 70 packed expert-major / `SPLASH_PACKED_MERGE` KILL
  (`w0-F8c-c.md:66`; `SHORTLIST.md:85-92`), plus 69 ABAB 11.95/11.52 < control 12.09–12.34
  (`w0-F8c-b.md:27`) and 60 −27% (`w0-F8b-b.md:26`). **Changed condition, with numbers:** the 70 kill's
  stated cause was the 5-iovec gather at 1,588 MB/s, while the same note measures one contiguous preadv
  at 3,270 MB/s (2.06×) — the gapless rebuild also removes the 0.86 GB of per-projection padding
  (MEASURED above) that the 5-iovec path had to read. The byte-inflation cause of the 69/60 kills
  (+7…+15% MB/tok) is therefore addressed at source, not waived. Spec.md:21 permits an SSD layout change
  only on offline proof — the test below is that proof gate. If the gapless contiguous read still shows
  >1% overread or <3,000 MB/s, the idea is dead and nothing in L31 survives.
- **cheapest offline test:** no model. (1) From the current `experts.idx`, emit a gapless layout plan and
  assert native-byte sum is unchanged at 50,292,326,400 B and padding sum is 0 (sabotage: keep one
  padded projection → the assert must fire). (2) Microbench on the rebuilt file, 16 KiB-aligned,
  F_NOCACHE, QD 1/4/8: (a) 3 far preadvs, (b) 5-iovec gather, (c) one contiguous preadv; require
  (c) ≥3,000 MB/s and ≥1.5× (a) with ≤1% overread. (3) Replay `routes.jsonl`
  (`69…/t3/oracle/routes.jsonl`) demand misses through a gapless-layout simulator charging overread
  and deinterleave; require MB/token ≤ BASE +1%. Sabotage: inflate gap bytes 10× and confirm the
  simulator's MB/token rises by ≥1% — if it does not, the script is reading the wrong field.
- **confidence:** **low**. The 1.51× contiguous-read microbench has never survived an implementation
  here (1,588 MB/s did), the +14% byte penalty's full cause is NOT FOUND (the scratch note is gone), and
  even the optimistic bound is 15.3 tok/s. Worth one offline kill test, not a build slot.

### IDEA keep the 16 KiB-aligned per-projection pieces as the overlap quantum (guardrail, not a gain)

- **lens / stance:** L31 / integrator with L17 (idle gaps), L20 (cross-layer pipelining), L24 (drafter
  placement).
- **mechanism:** do **not** merge. Keep today's 16 KiB-aligned ~0.7 MB projection pieces
  (`ExpertStore.cpp:295-301,1759-1777`), `kAheadPieceBytes=1 MiB` (`:293`) and the 4 MiB grouped runs
  (`WeightImages.hpp:19`) as the schedulable quanta, so a layer-`l+1` demand batch can be issued while
  the GPU finishes layer `l`'s fixed work. Merging (dead in three A/Bs) would remove those issue points.
- **exact because:** scheduling order only; the expert set, repack order and acceptance rule are unchanged.
- **memory delta:** 0 MB — this is the shipped behaviour.
- **gain arithmetic:** the gain belongs to the overlap pair, not to L31: FACTS.md:133 says `o ≈ 0` today
  and FACTS.md:138-142 gives h=1 → **14.7 tok/s**, h=1+R 6.69 → 20.3, h=1+R 6.69−12.4% bytes → 23.1.
  L31's contribution is preserving the precondition; it adds no tok/s on its own. Prerequisite to check
  first: SSD busy % at 10.7 GB is NOT MEASURED (FACTS.md:148-149) — if there is no idle time, there is
  nothing to fill and this guardrail is vacuous.
- **dead-list check:** explicitly does not re-propose any killed merge; no new mechanism to kill.
- **cheapest offline test:** replay `SPLASH_EXPERT_SLOT_TRACE` read_start/read_finish events
  (`ExpertStore.cpp:1880-1887`) to compute SSD busy % and idle-gap histogram at the shipped config;
  kill if idle <5% of cycle time.
- **confidence:** med that the guardrail is correct; low that overlap is achievable at all here.

## Bottom line for the coordinator

L31 has **one** testable cross-lens combination (gapless file + contiguous read + repack deinterleave)
and **one** guardrail. Neither reaches 24.4: the SSD-rate ceiling is 15.3 tok/s and the realistic L31
bound is ~12.3. The pair is worth an offline kill test because it flips two individually losing changes
into a small gain; it is not a stage in the 2× plan unless the offline test beats 3,000 MB/s with ≤1%
overread.
