# L31 — Read size and alignment (stance: physicist)

## BOUND (the real contribution of this lens)

L31 can only touch the SSD-transfer term and the per-read host term of wall time. It cannot change
bytes/token, hit rate or τ — those belong to lenses A/B and are fixed here.

Using the adopted frame (FACTS.md:128-149):
`wall_cycle = G + B(1−f)/R`, with G = 32.73 ms, R = 4.84 GB/s, f = 0.301,
B = 472.6 MB/token × 2.055 tok/cycle = 971 MB/cycle (FACTS.md:14-15,132).

- SSD term at BASE = 971×0.699/4.84 = 140.2 ms/cycle = 83% of the measured 168.2 ms/cycle.
- **Absolute ceiling of ALL SSD-rate levers (L31+L32 together):** R→6.69 GB/s
  (FACTS.md:86) gives 140.2→101.4 ms/cycle, wall 134.1 ms/cycle, 65.3 ms/token
  → **15.3 tok/s** (matches FACTS.md:140). That is +25.7%, i.e. L31 cannot by
  itself get past 12.19×1.257 ≈ 15.3 even if it captured the entire SSD-rate lever.
- **L31's own measured sub-levers** are far smaller:
  - read size 4.53→4.70 GB/s saves **1.4 ms/cycle = 0.8%** (DERIVED,
    `67-decode-2x/discussion/02-answer.md:3`); the same file shows an ideal-transfer
    ceiling of 27.7 ms at 4.70 GB/s but that is a transfer-rate upper bound that
    assumes zero overread and zero per-layer queue drains, and the "bigger reads"
    A/B was KILLED (wait 80.5→85.6 ms, bytes 239→287 MB;
    `work/w0/w0-F8c-c.md:6`, source `00-fable-decode-answer.md:19-20`).
  - 16 KiB alignment padding waste = **0.0224%** of the 8.67 GB arena
    (MEASURED, `70-sixteen-at-10gb/ideas/SHORTLIST.md:99-100`) — irrelevant to tok/s.
  - merged/adjacent reads: implemented path measured **1,588 MB/s = 0.73× SLOWER**
    than 3,270 MB/s contiguous (MEASURED, `SHORTLIST.md:87-92`).
  - within-cycle read dedupe = 0.00% duplicates, perfect ceiling 0.48% (gate 10%)
    (`SHORTLIST.md:96-98`).
  - direct-to-Metal preadv KILLED, 3 independent blockers (F8a-b.md:44,
    `31-direct-arena-reads/implementation_notes.md:24,39-42`).
- **Generous host-overhead bound:** host staging 10.78 + pickup 3.48 + submit 2.28
  = 16.54 ms/cycle @15 GB (FACTS.md:45-47). If merging halved 196.5 reads/token and
  ALL of that scaled, save ≤8.27 ms/cycle ≈ 4.9% (DERIVED; GUESS to apply to 10.7 GB,
  where no per-bucket ledger exists — FACTS.md:48). Unreachable: 0 merge-eligible
  neighbours in the old census and the implemented merge was slower.

**Verdict: L31's realisable bound ≈ +1% (≈12.3 tok/s). It is a ~0–1% lens, not a 2x
lens, and it is largely already built into the shipped engine** — see
`wt-59-t4i/runtime/model/ExpertStore.cpp:288-301` (kAheadPieceBytes=1 MiB,
kAheadReaders=8, kPageBytes=16 KiB), `:1757-1808` (consecutive experts grouped into
one `count`-wide run, last piece widened to a whole page, `planPackedReads` merge),
and `WeightSource.cpp:82-126` (F_NOCACHE fd + separate F_RDAHEAD cacheable fd).

MEASURED offline check I ran (no model): parsed the shipped
`~/.kaplumba/models/splash-iq3-packed/experts.idx` (73,728 entries, 50,292,326,400
sum bytes, 51,152,846,848 dst span = FACTS.md:70's 51.15 GB). Consecutive *source*
gaps are mostly exactly the projection size (20,440/20,480 IQ2_S; 19,929/19,968
IQ4_NL down; 17,374/17,408 IQ3_XXS; 10,220/10,240 IQ3_S), i.e. projections ARE
adjacent in the shipped packed file, and every dst gap is a 16 KiB multiple
(540,672 / 933,888 / 638,976 / 704,512 / 475,136 / 884,736). So the
"0/24,576 merge-eligible" census (`SHORTLIST.md:87-88`) appears to predate the
shipped packed file and must be re-counted before anyone revives the merge idea.

---

### IDEA gapless batch-aligned packed read (fix the 5-iovec-gap kill)
- lens / stance: L31 read size & alignment / physicist (realisable part of the L31 bound).
- mechanism: The shipped `planPackedReads` path (`ExpertStore.cpp:1828-1842`) merges
  `count` adjacent projections but pads each projection to 16 KiB, producing the
  "5 iovecs with padding gaps" that measured 1,588 MB/s. Rebuild
  `splash-iq3-packed/experts.bin` so projections are **back-to-back with no per-projection
  pad**, page-align only the start/end of each whole batch (one layer's run), and
  issue ONE preadv per batch; deinterleave into MDGG planes in the existing GPU repack
  kernel. Keep the fixed per-expert/per-projection combine order so outputs are unchanged.
- exact because: identical native bytes reach the same staging places in the same
  order; only the transport and the file's internal padding change. No quantisation,
  no route, no acceptance-rule, no combine-order change. Greedy tokens and the sampled
  distribution cannot differ.
- memory delta: 0 MB (no new buffers; packed file is on SSD, repack already exists).
- gain arithmetic: microbench ceiling for contiguous vs 3 far preadvs is 3,270 vs
  2,163 MB/s = 1.51× (MEASURED, `SHORTLIST.md:89`). Applied to the 140.2 ms/cycle
  SSD term this would be −46.6 ms/cycle → 121.6 ms/cycle → 16.9 tok/s (DERIVED,
  OPTIMISTIC: assumes the microbench ratio transfers to the 4.84 GB/s effective rate,
  which it does not — queue drains and page-cache f are already inside R). Realistic
  L31 bound stays ≤1.4 ms/cycle → 12.3 tok/s (DERIVED, from `02-answer.md:3`).
- dead-list check: closest = "70 packed expert-major file / SPLASH_PACKED_MERGE"
  KILL at `work/w0/w0-F8c-c.md:66` / `SHORTLIST.md:85-92` (1,588 MB/s = 0.73× slower).
  Changed condition: that kill's *stated cause* was the padding-gapped iovecs; this
  proposal removes them. Also my MEASURED re-parse above shows the shipped packed
  file already has adjacent projections, so the "0/24,576 eligible" premise is stale.
  If the gapless rebuild still measures <3,270 MB/s, the idea is dead.
- cheapest offline test: (1) re-count merge-eligible neighbours in the current
  `experts.idx`; (2) `preadv` microbench (no model) of a 20–50 MB contiguous batch of
  packed projections vs today's per-projection pieces on the same file, then replay
  `routes.jsonl` demand misses through a gapless-layout simulator charging overread
  and deinterleave. Kill if contiguous rate <3,000 MB/s or overread >1% of bytes.
- confidence: low — the 1.51× microbench never survived implementation once, and
  bigger reads previously raised bytes/token.

### IDEA F_NOCACHE page-aligned fd for confirmed demand misses
- lens / stance: L31 alignment/read-path efficiency / physicist.
- mechanism: `WeightSource.cpp:82-126` opens `file` with F_NOCACHE by default and a
  second `cacheFile` with F_RDAHEAD; shipped SELECTIVE_CACHE=unbounded routes expert
  reads through the cacheable fd. `ExpertStore.cpp:295-300` measures 9.3 GB/s for
  whole-page-widened F_NOCACHE straight-to-memory reads vs 8.1 GB/s through the buffer
  cache. Route only demand reads already **known** to miss the page cache through the
  F_NOCACHE fd, leaving all prefetch/hit traffic on F_RDAHEAD so f=0.301 is preserved.
- exact because: same bytes, same destination staging place; only the kernel transport
  changes. No model arithmetic or ordering changes.
- memory delta: 0 MB (both descriptors already open).
- gain arithmetic: 8.1/9.3 ⇒ up to 14.8% off the physical SSD term — 140.2 ms × 0.148
  = 20.7 ms/cycle ⇒ 147.5 ms/cycle ⇒ 13.9 tok/s (DERIVED UPPER BOUND). Realistically
  the 4.84 GB/s fitted R already absorbs this, so expect ≤1.4 ms/cycle (0.8%) → 12.3
  tok/s. Whether misses can be identified before issue is NOT FOUND in saved data.
- dead-list check: closest = D07 "arena/page-cache exclusive victim cache" KILL
  (`work/w0/w0-F8d-a.md`, `w0-F8e-a.md`: "7.25% hits, 7–7.5% slower than F_NOCACHE")
  and "page-cache double-copy" kill (FACTS.md:118). Changed condition: this keeps
  F_RDAHEAD and the existing page-cache L2 intact, changing only the fd for reads that
  are proven misses — D07 changed the cache policy itself. If no cheap miss predictor
  exists, it merges into the dead reader/prefetch family and should be killed.
- cheapest offline test: a mincore() census is impossible on saved routes (page-cache
  state not recorded) — instead replay `routes.jsonl` to see whether a demand read's
  page-cache miss is predictable from slot/route history before issue; if not, KILL.
- confidence: low — the transport win is real in a microbench but the miss-detection
  prerequisite is absent, and the whole reader/prefetch lever family is dead.

No third idea: every other L31 sub-lever (bigger reads, reader count, dedupe,
alignment padding, direct preadv) is already on FACTS.md §Dead with a measured kill
number.
