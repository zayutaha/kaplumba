# L37 / contrarian — reference engines on disk: frame attack

## Verdict: zero ideas survive the frame

The reference engines on disk are all-resident GPU engines (llama.cpp, exllamav3, omlx) or a
4x-NVMe / 500 GiB-RAM / RTX-3090 offload stack (lean-qwenflash). None of their decode mechanisms
reduces **bytes per token** in our 10.7 GB single-SSD regime, and the one that produces a large
speedup is explicitly non-exact. Their remaining mechanisms are already in the shipped engine or on
our dead list. I found one exact, concrete, not-yet-killed item (device-side landed-flag wait) and
include it below only to show its ceiling: it cannot move the needle.

## What must be true for L37 to contribute to 24.4 — all four fail

1. **A reference trick must attack bytes/token, not fixed time.** Required: ≤185 MB/token
   (FACTS.md:33) or a page-cache/overlap change worth the rest of the gap. Reference decode tricks
   are kernel, sampler and lane-scheduling work — all of which sit in the fixed G bucket.
   FACTS.md:138: hiding **all** fixed time (h=1) gives **14.7 tok/s**, i.e. +20.6% over 12.19 —
   not 24.4. This is the killer number.

2. **A byte reduction must beat perfect replacement.** Belady@2362 alone = 19.7 tok/s
   (FACTS.md:36-38 / 19.0 at FACTS.md:143). The best combination in the whole frame model —
   h=1 + 6.69 GB/s + remove all 12.4% unused prefetch — is 23.1 tok/s (FACTS.md:142), still 5.6%
   short. No reference engine contributes a byte-reduction term to that stack.

3. **The ported mechanism must be exact.** lean-qwenflash's biggest lever is the AVX2 CPU lane:
   8.28 → 15.30 tok/s (+85%, `reference/lean-qwenflash/qwen38-flash-offload/docs/results.md:190`).
   Its own doc says "decode is not bit-exact", mean KL 0.0047, top-1 0.986
   (`.../docs/how-it-works.md:113-116`). Even if we ignored exactness, transferring +85% to our
   12.19 gives **22.6 tok/s** (DERIVED: 12.19×1.85) — still short. It needs a 55 GiB pinned RAM
   tier we do not have and cannot add (memory cap, no new hardware).

4. **The host/geometry must match.** lean-qwenflash is Qwen3.8-Flash-Next with 42 MoE layers ×
   288 experts, top-8, EXL3 3.05 bpw, on 4×9100-PRO RAID0 (~26 GB/s ceiling)
   (`.../docs/how-it-works.md:3-4`, `.../docs/results.md:3-7,95`). Ours is 48 layers, 512
   experts/layer, top_k 10, IQ3_S, one SSD at 6.69 GB/s ceiling (FACTS.md:64-70,86). Its
   "16 GiB cap" result of 8.28 tok/s exact / 14.38 non-exact (results.md:29-30) is on *more*
   hardware than ours.

## The angle everyone missed

**Our engine already beats the reference in the exact regime.** lean-qwenflash `nvme-exact` at
55 GiB = 8.28 tok/s and `exact` with 111 GiB free RAM = 12.57 tok/s (results.md:27,30). Our
shipped 12.19 tok/s at 10.7 GB (FACTS.md:12) is **+47%** over their exact NVMe mode and within
3% of their all-RAM exact mode (DERIVED: 12.19/8.28=1.47, 12.19/12.57=0.97). Porting their
tricks therefore has a *negative* prior: on the one metric that matters (exact decode tok/s at a
small memory cap) we are already the faster engine.

Everything else the references do is already ours:
- positional `pread` on a reader pool at 9.3 GB/s, chosen over mmap gather
  (`reference/omlx/docs/MoE_Expert_Offload.md:147-166`) → FACTS.md:83 (pread/preadv, 8 readers).
- page cache as a free L2: omlx found *lower* residency faster because freed RAM goes to the
  page cache, 6.5 vs 3.4 GB/s effective (omlx doc:189-195) → FACTS.md:87-88 (READ_CACHE,
  +1.72 tok/s). Same trick, already shipped.
- next-layer prefetch: lean-qwenflash's +13% (how-it-works.md:166-173) → our 1-layer lookahead
  (FACTS.md:80) and the D30 null (FACTS.md:26, dead list:114). omlx has *not* even built it
  ("deliberately not in v1", `omlx/omlx/patches/moe_expert_offload.py:408-410`).
- LRU cache + IO batching (omlx doc:147-156, code:301-308) → our LRFU/shared pool; all
  replacement variants dead (FACTS.md:115).
- `reference/splash` is an ancestor of our own engine (ExpertStore.cpp / SsdReaders.cpp), not an
  independent source of tricks.

Only one reference mechanism is new to us and worth flagging to another lens: the **exclusive**
RAM tier with DMA write-back on eviction (how-it-works.md:61-75, 175-185) is a concrete
implementation pattern for D07/T10's victim-cache census — but it changes overlap/f, not bytes,
so its full value is already inside the 23.1 ceiling above.

## Idea record (ceiling demonstration, not a proposal to implement)

### IDEA device-side landed-flag wait to remove per-layer host sync
- lens / stance: L37 reference engines / contrarian (ceiling demo).
- mechanism: port lean-qwenflash §5 (`.../how-it-works.md:133-154`): device writes unique picks to
  a mapped ring, a pinned controller plans lanes, a per-expert `landed` flag is set by the reader
  thread after the last byte, and the Metal copy kernel waits on that flag **on device** instead
  of the host driving a per-layer sync. Our engine still books "pickup + signal 3.48 ms/cycle"
  and "submit gap 2.28 ms/cycle" @15 GB (FACTS.md:46-47).
- exact because: purely a wait/scheduling change; routes, expert bytes and reduction order are
  untouched. Same rule as the reference: only mark resident after bytes land.
- memory delta: ~0 MB (one flag word per staged expert inside existing 0.220 GB staging).
- gain arithmetic: remove all 5.76 ms/cycle → 168.2→162.44 ms/cycle → 12.19×168.2/162.44 =
  **12.62 tok/s** (DERIVED, optimistic upper bound; the ledger is @15 GB). Hard cap 14.7 tok/s
  from FACTS.md:138. (GUESS that any of it transfers to 10.7 GB.)
- dead-list check: closest is "dispatch fusion 0.041 ms/cycle (70 T16)" / L27 host overhead
  (FACTS.md:120); not killed, but bounded to ~3% and therefore irrelevant to a 2x target.
- cheapest offline test: no model — statically count host sync points per decode layer in
  `wt-59-t4i/runtime/model/ExpertStore.cpp` and `Engine.cpp`; feed the count into
  `model/speed_model.py` as a G reduction. Do **not** spend a live A/B on it; the frame model
  already bounds it below the target.
- confidence: high that it is exact and real; high that it cannot contribute to 24.4.

## Conclusion for R3/R4

No reference-engine mechanism on disk supplies a byte/token reduction, a larger page-cache
fraction, or a higher SSD rate in our regime. The only large one is non-exact and needs hardware
we cannot have. Recommend the coordinator spend kill-test budget on L28/L32/L17 (CPU lane, SSD
rate, overlap) rather than on porting reference code; L37 should be recorded as a no-go lens with
the 14.7 tok/s cap as the reason.
