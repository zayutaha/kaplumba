# L43 — Memory reshuffle 2 (KV/GDN state, lane state, PLE, lm_head residency)
# stance: archaeologist — engine `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`

## Headline (read this first)
Every half-built / flag-gated mechanism I found in this area is either **already on**, **already
live-killed**, or **too small to matter** at 10.7 GB. The entire movable pool that L43 can address
is KV 0.109 GB + lane/GDN state 0.276 GB + state staging 0.119 GB = **0.504 GB**
(FACTS.md:56-58, MEASURED/DERIVED); the cache curve says +300 MB of arena buys only +0.9 pt hit
(README.md:20, D16), i.e. Δreads/token ≈ 196.5×(0.471/0.480) = 192.8 → −3.7 reads ≈ −8.9 MB/token
→ −1.26 ms/token → **+0.2 tok/s** (DERIVED from FACTS.md:14,15,24). Even reclaiming *all* 0.504 GB
gives ≈ +1 tok/s. L43 cannot approach 24.4 tok/s (needs ≤185 MB/token, FACTS.md:33). The only
large memory in this lens — lm_head 0.53 GB Q6_K and dense attn/GDN ≈1.9–2.0 GB — is fixed because
format change is forbidden and it is read every token (FACTS.md:55). Recommendation: do not fund
L43 as a speed lever; at most treat the three items below as stackable minor memory hygiene.

## Mechanisms found (archaeology inventory)
- `SPLASH_MAXIMUM_CONTEXT_TOKENS = 1048576` / `SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS`
  (ExecutionGeometry.h:8-15). Tuned for the 4× YaRN window, not 16k. But actual allocation is
  context-sized: `warmupKvPages = ceil(2048/32) = 64 pages` (Model.hpp:599-602) and at 16k context
  idle KV is 0.109 GB (FACTS.md:58). For INT8 the extent alignment is 128 pages (PagedKv.hpp:256-268)
  → minimum extent ≈ 103 MB, which is what is resident. **Not a tunable over-allocation.**
- `SPLASH_PREFILL_GROUP_CHUNKS` (RuntimeArenas.hpp:73-86): opt-in, −129 MB prefill arena per chunk
  dropped. Half-built but a TTFT/peak-only lever; resting footprint unchanged (D06, 72 tasks.md:34-37).
- `SPLASH_DECODE_LANES` (RuntimeArenas.hpp:40-49): already defaults to 1 lane. D05 KILL
  (72 tasks.md:26-29). No reclaim; arena is fixed 4950M for 1/2/4 lanes.
- `CompositeStateLayout::kLaneGdnCells = 2` (StateLayout.hpp:83, QwenState.cpp:320,336-341,371):
  the second GDN cell is the parity buffer for exact speculative verify (activeParity ^ 1);
  `SPLASH_KEEP_LANE_AUX_COPY=0` is a flag-gated A/B but changes kept-lane continuation exactness.
  **Not removable without breaking exactness.**
- State staging 0.119 GB = one-state SSD state-tier quota (MemoryPlan.hpp:140-143; FACTS.md:57):
  removable only by dropping the SSD state tier (feature loss).
- `SPLASH_EXPERT_DECODE_BYTES` scratch/lend (ExpertDecodeBudget.hpp:58-61; Runtime.cpp:4011-4013):
  D23 WAIVER + live KILL (72 tasks.md:17-19, FACTS.md:119). Off by default.
- `SPLASH_WARMUP_ALLOC_ONLY`, `SPLASH_SKIP_COMPOSITE_WARMUP`, `SPLASH_KEEP_LANE`, `SPLASH_IDLE_REPLAY`
  (shipped splash-chat:31-41): warmup/cross-turn features; TTFT and L42 lens, not L43 speed levers.
- PLE row cache: `--ple-memory 25165824` = 24 MiB (splash-chat:75), streamed via SparseRowStore;
  too small to be a lever. lm_head Q6_K 0.53 GB is loaded whole and used every token — no
  streamed/lower-precision path exists that keeps exactness (FACTS.md:55).

---

### IDEA 1 — Shrink the INT8 KV extent to one 16k-sized runway (no long-context metadata)
- lens / stance: L43 memory reshuffle 2 / archaeologist
- mechanism: `SPLASH_MAXIMUM_CONTEXT_TOKENS` (ExecutionGeometry.h:11) and `kAllocationExtentTargetBytes
  = 128 MB` (PagedKv.hpp:116) are sized for a 1M-token YaRN window. At `--max-context 16384`
  only 64 runway pages are needed (Model.hpp:599-602), but INT8 scale alignment forces a
  128-page ≈ 103 MB extent (PagedKv.hpp:256-281). The `slimmable()`/`kvWindowFloorPages` path
  (PagedKv.hpp:93-98,249-254; MemoryPlan.hpp:98) can drop windowed layers' K/V from old pages.
  Idea: cap the physical KV plan at the 16k context and drop the Slim machinery, reclaiming the
  delta between the 103 MB extent and the ~bits actually needed.
- exact because: dropping a windowed layer's K/V for pages no row's window reaches is exact by
  the layout's own window invariant (PagedKv.hpp:164-169,200-204); resizing the runway only changes
  allocation, not values.
- memory delta: ≤ −0.109 GB KV; if lent to arena, +109 MB slots. Total stays ≤10.7 GB.
- gain arithmetic: +109 MB arena → +0.9×(109/300) = +0.33 pt hit (DERIVED, linearising README.md:20)
  → reads/token 196.5→195.1 → −1.4×2.405 = −3.4 MB/token → −0.48 ms/token (FACTS.md:24)
  → 12.19→12.26 tok/s (DERIVED). Far below 24.4.
- dead-list check: 16 elastic-kv-budget KILLED (+300 MB slots → +0.9 pt only, README.md:20);
  P06 256-token GDN checkpoints (SIXTY_SHORTLIST.md:87-89). Changed condition: none — same config.
- cheapest offline test: read `kv::Layout::extentPagesFor` for the shipped INT8 geometry (heads,
  headDimension, indexDimension from GgufFile metadata, no model load) and confirm minimum extent
  is exactly 128 pages; then check whether any page older than `windowTokens` is ever full.
- confidence: high that the gain is ≤+0.3 tok/s; low that any bytes are actually reclaimable
  (extent is already at its 128-page minimum).

### IDEA 2 — `SPLASH_PREFILL_GROUP_CHUNKS=1` to shrink prefill scratch at 10.7 GB
- lens / stance: L43 / archaeologist
- mechanism: RuntimeArenas.hpp:73-86 exposes an opt-in flag that lowers prefill group chunks from
  4 to 1, shrinking the prefill arena ~129 MB per chunk (−387 MB at =1). Half-built/flag-gated off;
  apparently tuned for the 15 GB config's prefill peak. Say what it does at 10.7 GB: lowers the
  per-command peak only, resting footprint unchanged.
- exact because: chunk count only changes command boundaries and scratch rows; split-invariance
  is already bitwise-proven for all cuts ≥33 rows (README.md:24), so tokens and sampling unchanged.
- memory delta: −387 MB prefill scratch at peak; 0 MB at rest. No arena growth (lend is inert).
- gain arithmetic: 0 MB at rest → 0 hit change → 0 tok/s (DERIVED). D06 already measured resting
  footprint 10.69→10.65 GB (noise) and +0.05 tok/s (inside spread) for a −449 MB right-size.
- dead-list check: D06 KILL final (72 tasks.md:34-37) and D04 high-water (SIXTY_SHORTLIST.md:79-81).
  Changed condition: none.
- cheapest offline test: none needed — D06 already measured it; re-proposal is a duplicate.
- confidence: high (already killed). Include only for completeness.

### IDEA 3 — Reclaim parity GDN cell + state staging for the single chat lane
- lens / stance: L43 / archaeologist
- mechanism: 1 lane holds `kLaneGdnCells = 2` GDN cells (StateLayout.hpp:83) for exact verify
  parity, plus draft rings/window; pool also keeps one-state SSD staging 0.119 GB. The archaeology angle:
  single-user chat admits exactly 1 lane (decodeLaneCount()=1), so if keep-lane/cross-turn were
  dropped, one parity cell (~0.138 GB) and the staging quota could be removed.
- exact because: **it is not** — the second cell is the activeParity^1 buffer a decode step reads
  while writing the other (QwenState.cpp:357-372); removing it changes retained-row state and
  hence tokens. Staging removal drops the SSD state tier (feature loss). Both violate the brief.
- memory delta: up to −0.257 GB (state), but at the cost of exactness/feature — disallowed.
- gain arithmetic: even if allowed, +257 MB → +0.77 pt hit → ~+0.6 tok/s (DERIVED); not 2x.
- dead-list check: D05 unused lanes KILL (72 tasks.md:26-29), D04 high-water (SIXTY #79),
  P12 cross-turn state KILL by exactness (72 tasks.md:9-11: int8 KV-state reuse changed answers).
  Changed condition: none.
- cheapest offline test: N/A — exactness gate fails by inspection (QwenState.cpp:357-372).
- confidence: high that this is a dead end.

## Bottom line
L43 contributes at most ≈ +0.2 to +1 tok/s (all from tiny arena growth), and every concrete
mechanism is already dead or disallowed. The 2x gap (12.19 → 24.4 tok/s, ≤185 MB/token) must be
closed by the SSD-overlap / page-cache-served fraction / wasted-byte levers in FACTS.md:144-149,
not by memory reshuffle. I propose **zero fundable ideas** from this lens; the three records above
are documented dead-ends so the coordinator does not re-fund them.
