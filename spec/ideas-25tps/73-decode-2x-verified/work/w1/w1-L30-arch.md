# w1-L30-arch — L30 (co-activation layout / read path), stance: archaeologist

Read FACTS.md, spec.md, LENSES.md, WORKER-RULES.md and the whole dead list before proposing. All engine
citations are from the read-only shipped tree `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (HEAD dfcca31 per
FACTS.md:11). No model was loaded; nothing built; no file edited except this report.

## Archaeological findings (the source is further along than the shipped config)

1. **The packed file already does physical co-location — of one expert's three projections.** `SPLASH_EXPERT_PACKED`
   points at `experts.bin` + `experts.idx`; `.idx` is `src_gguf_offset dst_packed_offset bytes` (live header:
   `902686720 0 921600`, `903608320 933888 921600` → gap 12,288 B < one 16 KiB page). Source:
   `ExpertStore.cpp:303-332`, head command shown below. Bytes are identical, only adjacency changes.
2. **A flag-gated, unit-tested merge that exploits that adjacency is OFF in the shipped config.**
   `SPLASH_PACKED_MERGE` (`PackedMerge.hpp:11-21`): unset = Off; `"1"` = every read; `"spec"` = read-ahead only.
   It is absent from `~/.kaplumba/bin/splash-chat:25-48`, so it is Off. It issues one `preadv` for gate+up+down
   of one expert, sending the two padding gaps to the run's *tail slack* in staging, "so no memory is added"
   (`PackedMerge.hpp:44-58`), with ≤1-page gap requirement (`PackedMerge.hpp:60-82`); byte accounting asserted in
   `dev/tests/engine/packed_merge_test.cpp:29-50`. Plumbed at `ExpertStore.cpp:1752-1753,1828-1851`.
   Its own commit reports a microbench: **0.7 MB reads 4.09 GB/s vs 2 MiB reads 4.76 GB/s** (+16.4%)
   (`git show -s --format=%B 58090d6`, MEASURED by author, not re-run here). A follow-up commit added `spec`
   mode because demand merging coarsens cancellation granularity (`git show cbb6a69`).
3. **The read scheduler never merges across pieces.** Each `Piece` becomes its own task
   (`SsdReadRequests.hpp:44-54`), the actual read is a single-range `::pread` (`SlotFile.cpp:278,455`), and
   `addGroup` only groups *native-adjacent* expert indices that are simultaneously due
   (`ExpertStore.cpp:2104-2110`). Consequently co-used experts (routing is effectively random across 512 ids)
   never share a read, and reordering the `.bin` alone cannot change this without a small engine change.
4. **Read-splitting flags exist and are also off** (`SPLASH_SPEC_PIECE_BYTES` / `SPLASH_DEMAND_PIECE_BYTES`,
   `ExpertStore.cpp:1762-1770`); they were explored in a different config (`spec/splash-deep-lookahead-default/bench/stack_ab.py:60-61,172`).
   They are a cancellation tool, not a bytes tool, and demand-splitting would increase syscall count at 10.7 GB —
   do not turn on by reflex.

## Offline simulation on the saved 10.7 GB route trace (my own run, MEASURED)

Streamed `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (82 MB, 28,416 `routes` records =
592 cycles × 48 layers), using only active `verify_rows` (mean ≈2.3, consistent with FACTS.md:15). Script printed:

```
distinct experts per layer/cycle: mean 20.63
contiguous runs/layer/cycle: NATIVE 19.56  POPULARITY 16.46  GREEDY-co-use 16.17
experts per run: NATIVE 1.05  GREEDY 1.28
run reduction GREEDY vs NATIVE: 17.4 %
```

Interpretation: with today's native ordering the ~20.6 distinct experts of a layer are almost all isolated
(1.05 experts/run), so "one read fetches several" essentially never happens. A *perfect static* co-use ordering
of the `.bin`/`.idx` would cut read ranges only 17.4% (to 1.28 experts/run) because routing has weak reusable
locality; popularity ordering alone gets 16%. **Bytes per token do not change at all** — this is a read-efficiency
(R/f) lever, not a bytes lever.

---

### IDEA A — Flip the half-built `SPLASH_PACKED_MERGE` (one read per expert, flag already exists)
- lens / stance: E L30 / archaeologist — implemented + unit-tested + microbenchmarked, env-gated off, absent from
  the shipped config.
- mechanism: Set `SPLASH_PACKED_MERGE=spec` (safer: only read-ahead) or `=1` in `splash-chat` ENGINE_ENV. No engine
  change, no file rebuild: `experts.bin` already stores each expert's gate/up/down within one page of each other
  (`ExpertStore.cpp:303-305`, `.idx` header above), so `planPackedReads` merges each expert's three 0.6–0.9 MB
  pieces into one ~2 MB `preadv`; padding goes to the run's tail slack, never a neighbouring expert
  (`PackedMerge.hpp:44-58,60-82`; `ExpertStore.cpp:1752,1828-1851`).
- exact because: the identical bytes land in the identical staging destinations; only the syscall boundaries and
  the padding sink change. `packed_merge_test.cpp:29-50` asserts gap/byte accounting; the GPU sees the same weights,
  so greedy tokens and the sampling distribution cannot change.
- memory delta: **0 MB** — "no memory is added" by construction (`PackedMerge.hpp:46-48`); no Cached Files growth
  (bytes are the same, only coalesced).
- gain arithmetic: microbench MEASURED 4.09→4.76 GB/s for 0.7→2 MiB reads (`git 58090d6`), +16.4%. Applying that
  factor to the calibrated effective R=4.84 GB/s (FACTS.md:131) gives R≈5.63 (DERIVED/GUESS: microbench→engine
  transfer unproven). At BASE B=971 MB/cycle, f=0.301 (FACTS.md:15,131-133), the read term is
  971×0.699/4840=140 ms; at R=5.63 it is 140×4.84/5.63=120 ms; wall 32.73+120=153 ms → τ 2.055/0.153
  = **13.4 tok/s (+10%)** (DERIVED). Absolute ceiling for the whole read-rate family is FACTS.md:140's R=6.69
  lever = **15.3 tok/s**. Cannot reach 24.4; stackable.
- dead-list check: closest is `spec/ideas-25tps/README.md:12` item 08 "hot-core-layout — contiguous hot parts,
  fewer small reads, ~+15%, disk microbench gate" — **never killed, still ungated**, and this is a strictly
  cheaper, already-built version of it. Spec 67's "no read-size/layout tricks" (`67-decode-2x/spec.md:11`) was
  lifted by the user decision that permits SSD layout on offline proof (`73…/spec.md:21`). 72 D19
  (`72…/tasks.md:23-25`) measured the SSD ceiling 6.69 < 6.875 gate and killed *Bucket C* — consistent with this
  idea's small ceiling, not a contradiction. Not zstd/KQuant/F_NOCACHE double-copy (FACTS.md:118-119).
- cheapest offline test: (i) replay the 24,576 `.idx` entries with `planPackedReads` (existing test binary,
  `dev/native.mk:487`) and assert every expert merges — zero model; (ii) D19-style 8-thread `pread` microbench on
  `experts.bin` at 0.7 MB vs 2 MiB to reproduce 4.09/4.76 here; (iii) only then a live 10.7 GB A/B of `=spec`
  vs `=1`, watching unused-prefetch bytes (12.4% today, FACTS.md:13) because coarser cancellation can eat the gain.
- confidence: **med** — code and byte accounting are proven, the 16% read-rate number is author-measured but
  not re-run here, and the cancellation trade-off at 10.7 GB is untested.

### IDEA B — Reorder the packed `.bin`/`.idx` by co-use and group reads by physical adjacency
- lens / stance: E L30 / archaeologist — the `.idx` indirection is an existing, unused hook for arbitrary physical
  layout; the read grouper is the half-built part that still assumes native adjacency.
- mechanism: Rebuild `experts.bin`/`experts.idx` offline so frequently co-used experts are physically adjacent
  (greedy co-occurrence order from my sim; popularity order captures most of it). `PackedExperts::at` maps GGUF
  offsets to arbitrary packed offsets (`ExpertStore.cpp:303-332`), so reorder is a pure data change. To actually
  fetch several co-used experts in one read, change `addGroup`/`emitPacked` (`ExpertStore.cpp:1744-1810,2104-2110`)
  to sort pending experts by their packed offset and emit one `Piece` spanning a run of adjacent packed experts
  rather than one per native index. Exactness of the staging destinations must be preserved by repack.
- exact because: only physical offsets and read extents change; the same expert bytes are staged into the same
  slots and consumed by the same fixed combine order. No quantisation, no expert skipping, no top-k change.
- memory delta: **0 MB** steady (same `.bin` size); watch that co-location does not raise Cached Files — a hard
  gate under spec.md:18 and FACTS.md:17.
- gain arithmetic: offline MEASURED ranges −17.4% (19.56→16.17 per layer/cycle), avg read 2.405 MB
  (FACTS.md:70) → 2.405×19.56/16.17≈2.91 MB (DERIVED). Bytes/token unchanged ⇒ no direct B reduction. Folding
  +21% read size into the 58090d6 size/rate curve (0.7 MB→4.09, 2 MiB→4.76) suggests only ~+3–6% R ⇒
  **+0.2–0.4 tok/s** (GUESS); hard ceiling remains 15.3 tok/s (FACTS.md:140). It may also raise page-cache-served
  f past 0.301 (FACTS.md:131) by making adjacent co-used experts share 16 KiB pages — unmeasured, and any
  Cached Files growth is forbidden.
- dead-list check: `README.md:12` item 08 "hot-core-layout" again — this is its literal proposal, newly bounded by
  my offline numbers; the changed condition is the user's 2026-11-21 permission (`73…/spec.md:21`) plus a saved
  10.7 GB trace that did not exist when item 08 was written. Spec 67's layout ban no longer applies. 72 D19 and
  FACTS.md:86 (6.69 GB/s ceiling) bound it below the 24.4 target but do not kill a stackable +0.2–0.4.
- cheapest offline test: my streamed script (command in notes below) already bounds the range reduction; next,
  build a scratch reordered `.bin`/`.idx` and re-run the same range-count sim against physical offsets with a
  byte-for-byte comparison of the `.idx` mapping (permutation only). Then microbench locality; kill if Cached Files
  rises or the range reduction cannot be reproduced.
- confidence: **low** — exactness is easy but the measured upside is small, an engine read-grouping change is
  required, and the page-cache side effect is unknown. Do not spend a live slot before IDEA A is priced.

## Notes / exact commands
- Trace sample (never whole file): `head -n 2 spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl | cut -c1-2000`.
  `inverse` is length 88 and **parallel to `selected`** (8 rows × 11 slots), not indexed by expert id.
- Packed index: `head -n 3 ~/.kaplumba/models/splash-iq3-packed/experts.idx`; files are 48G `.bin` / 2.2M `.idx`.
- Sim: streamed Python over the 82 MB jsonl, building per-layer co-occurrence from active `verify_rows` sets,
  then counted contiguous runs under native / popularity / greedy-co-use orderings (10–15 s, no model).
  Greedy order per layer: start with most frequent expert, then append the expert with max co-occurrence with the
  last 32 appended.
- Cross-check for the coordinator: FACTS.md:13 says avg read 2.405 MB but my trace shows only ~20.6 distinct
  experts/layer/cycle; those two use different "read" definitions (logical request vs syscall) — worth resolving
  before anyone books a syscall-count gain.
