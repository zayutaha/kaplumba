# L23 (integrator) — direct-to-Metal reads: what actually blocks it, and the one pair worth testing

## Correction to the lens premise (read before the idea)

1. **The SSD→staging leg is *already* a direct CPU read into a Metal buffer.** `readPiece()` reads with
   `pread`-class calls straight into `staging.contents()` (`ExpertStore.cpp:1872-1876`), and *both* the
   staging and the arena are ordinary `BufferStorage::Shared` Metal buffers (`ExpertStore.cpp:1340,3898,3910`).
   There is no CPU staging copy (`README.md:24`; `w0-F7-b.md:17`). The only remaining move is the GPU
   `moe_expert_load` kernel (`ExpertStore.cpp:3172`; `gguf_repack.metal:224-239`), which **bit-repacks**
   GGUF native rows into the arena's three plane images — a format transform, not a copy.
2. **The L32 report's structural kill (`w1-L32-inte.md:13,47`) is wrong on the memory-rule reason.**
   Reading straight into arena slots needs no `mlock` and no `newBufferWithBytesNoCopy`: the arena is a
   Shared buffer, not a file mapping. The killed 69 R7 variant wired ~9 GB of *mapped file pages*
   (`FACTS.md:118`; `69…/implementation_notes.md:236-270`) — a different mechanism. The real blockers are
   (a) the bit-repack and (b) **read coalescing**: `SPLASH_PACKED_MERGE` and consecutive-expert grouping
   depend on staging being a compact, contiguous landing area (`ExpertStore.cpp:1745-1861,1872-1907`).
3. **Freeing the 0.220 GB staging buffer buys very little.** It is 80 places × 2.662 MB worst-case native
   (`ExpertStore.cpp:583-587,353-363`; FACTS §Model shapes) = ~213 MiB, matching `FACTS.md:54`. At
   2.006 MiB/slot that is ~+110 slots, 2362→2472. From the 10 GB LRU curve, 2362 slots = 53.0% and
   3000 = 59.8% (`69…/implementation_notes.md:130-131`): +110 slots ≈ **+1.2 hit points** (DERIVED),
   ≈ −1…−2% bytes, ≈ **+0.1–0.2 tok/s** (DERIVED, using 4.84 GB/s and τ=2.055; `FACTS.md:20,15`).
   Near the capacity cliff only a *large* arena change moves the needle; +4.7% does not.

## What the shipped stack does that blocks this lens

- **Staging is the coalescing point, not just a bounce buffer.** Demand reads are grouped as consecutive
  experts in consecutive places and merged (`SPLASH_PACKED_MERGE`), giving the 5.77 GB/s logical rate
  (`FACTS.md:16,86`). A slot is one expert in three separate plane regions; direct reads would scatter one
  expert over up to 9 arena offsets (`gguf_repack.metal:237-239`), destroying the read sizes that the SSD
  ceiling depends on (fragmented 3.2–3.4 vs repacked 5.1–5.9 GB/s, `w0-F7-b.md:21`). That is why flat
  prefetch/refill ideas failed (D30: hit +5 pt, tok/s flat, `FACTS.md:25`).
- **READ_CACHE + selective cache make the page cache the real L2** (f=0.301 of read bytes, +1.72 tok/s,
  `FACTS.md:88,129,113`). A new on-disk image must keep using the cacheable fd or it loses that 30%.
- **The layout is per-(block, format)**: the packed file today stores *native* GGUF bytes adjacent
  (`ExpertStore.cpp:303-306`; measured: `experts.bin` 48 GB, `experts.idx` 2.2 MB / 73,728 lines). Only
  40 GiB free on the volume (`df -h`), so a second 48 GB slot-image file cannot be staged safely — the
  file must be replaced in place, or regenerated from the GGUF originals.
- **h makes the repack saving disappear.** In the calibrated frame (`FACTS.md:131-145`), h=1 hides all
  fixed GPU+host work under reads; the 2.59 ms/cycle repack (`FACTS.md:43`) is then already free. L23's
  GPU-time half and the overlap lever are **substitutes, not multipliers** — booking both double-counts.

---

### IDEA SLOT-IMAGE DIRECT READ — pair L23 with L18/L20 (overlap), not with L01/L02 (bytes)
- lens / stance: L23 × C (L18/L20/L22), integrator.
- mechanism: Offline rewrite the 48 GB packed expert file into **per-expert slot images** whose bytes are
  already the `gguf_repack_group` plane0/plane1/meta output. In `ExpertStore::Impl::readPiece` read those
  images with `pread` directly into the recycler-chosen arena slot (`staging.contents()` →
  `arena + q.planes[i] + slot*q.slot_bytes[i]`), and drop `moe_expert_load` + `stage()`'s job/source/grid
  writes. This removes the **serial edge** read → stage → GPU repack → `completeStaged()` → combine
  (`ExpertStore.cpp:1419-1450,1945-2213`), which is what currently forces each layer's fixed work after
  its reads. The slot image is format-specific but slot-geometry-independent, so any slot of that size can
  receive it. Keep staging only as a coalescing buffer until the offline read-size test below passes.
- exact because: the pre-repacked bytes are bit-identical to the shader's output — same quant codes,
  same meta bytes, same plane addresses, same MoE matvec and same fixed combine order; routing, verify
  set and sampler untouched. Exactness is proved offline by a CPU port of `gguf_repack_group`
  (`gguf_repack.metal:38-239`) over every quant format and a byte-for-byte comparison on a sample.
- memory delta: −0.220 GB staging, +0.220 GB arena (~110 slots) → total unchanged, ≤10.7 GB. Disk:
  replace (not add) the 48 GB file; no extra Cached Files, no wired memory.
- gain arithmetic: at 15 GB the repack is 2.59 ms/cycle on 179 MB/cycle demand bytes
  (`FACTS.md:43`; `29-cycle-reconcile/evidence/reconcile.md:40`). Scaling to 10.7 GB's 194 MB/token
  demand (`FACTS.md:13`: 267.26 GB/1377 tokens) gives ~2.0× → **~5.3 ms/cycle** (DERIVED/GUESS; ranges
  2.6–13 ms depending on whether unused prefetch is repacked). Cycle 168.2 ms → ~163 ms → 12.6 tok/s
  (DERIVED). +110 slots ≈ +0.1–0.2 tok/s. **But under h=1 both are 0** — this idea's only real payoff is
  as the *dependency* that lets L18/L20/L22 hide fixed work: frame h=1 = 14.7, h=1+R=20.3,
  h=1+R−12.4% = 23.1 (`FACTS.md:136-145`); book zero extra tok/s for L23 in any forecast that already
  books h=1.
- dead-list check: closest = 69 R7 file-backed arena + mlock / without mlock (`FACTS.md:118`;
  `69…/implementation_notes.md:236-270`) — changed condition: no file mapping, no wiring, ordinary Shared
  buffers; the on-disk *layout* changes, the quantised values do not. Second closest = PACKED_MERGE A/B
  (11.95/11.52, slower, `w0-F4-c.md:18`) — that killed changing the *read merge mode*, which is exactly
  the coalescing this idea risks losing; hence the read-size gate below. spec.md:21 permits SSD layout
  change with offline proof; spec.md:31 forbids file-backed Metal buffers, not file repacking.
- cheapest offline test: (1) stream ≤2 GB of `experts.bin`, run a Python/numpy port of
  `gguf_repack_group` per quant format, compare repacked byte size to native — KILL if the slot image is
  >5% larger (no in-place replacement, only 40 GiB free). (2) On `routes.jsonl`, per cycle×layer take the
  union of active verify rows' experts, count distinct 16 KiB extents touched under current merged
  staging vs direct-to-slot; KILL if direct reads create >3× more extents or shrink the mean read below
  ~256 KiB (the 3.2–3.4 GB/s regime). (3) Sabotage: shuffle expert→slot mapping in the extent counter and
  confirm the coalescing advantage disappears.
- confidence: **low** — exactness and memory are tractable, but the coalescing gate is likely to kill it,
  and the 48 GB file rewrite has no headroom on this volume. Recommend: do **not** fund a standalone
  implementation stage; at most a one-day offline gate, and only promote if the stack plan needs h and
  L18/L20 cannot reach it another way.

### Blocked pairs (reported, not proposed)
- **L23 × L02 (free 220 MB → arena) is a false multiplication under h=1**: extra slots cut SSD bytes,
  which h already made cheap; and D23 showed a *dynamic* lend (+0.8 GB) decays to +0.39 tok/s inside
  spread (`72…/tasks.md:17-19`). The static 110-slot gain here is real but ~+0.1–0.2 tok/s.
- **L23 × L10/L11/L13 (more verify rows) is anti-complementary**: each extra row widens the expert
  union read into staging (`FACTS.md:79`); removing staging makes each row's read scattered. The more
  rows the stack verifies, the more staging is worth keeping.
- **L23 × L30 (co-activation layout) is the one positive pairing**: if expert bytes can be placed so a
  direct-to-slot read still covers several co-used experts in one 16 KiB-aligned extent, both the repack
  edge and the request count fall. Unproven; needs the offline extent test above on `routes.jsonl`.
