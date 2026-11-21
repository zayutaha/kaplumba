# L23 (contrarian) — Direct-to-Metal reads: attack the frame

## Verdict
L23 is a naming trap. The read already lands **directly in a Metal shared buffer**. There is no CPU→Metal
staging copy to drop. What remains is a GPU *format transform*, and it is ~1.5% of a cycle. L23 cannot
contribute materially to 24.4 tok/s as a standalone lever; it is byte-neutral and τ-neutral.

Proof (read-only source, no build):
- `ExpertStore.cpp:3910` allocates `impl.staging` as `backend.allocateBuffer(..., BufferStorage::Shared,
  "experts/staging")`; `MetalBackend.mm:1035-1036` maps `BufferStorage::Shared → MTLResourceStorageModeShared`.
- `ExpertStore.cpp:1875` builds the read destination as `staging.contents() + run.at + ...`; `WeightSource.cpp:33`
  calls `pread(fd, bytes.data(), ...)` straight into it. `WeightSource.cpp:166` is the same path. **pread → shared
  Metal memory, no intermediate CPU buffer.**
- `ExpertStore.cpp:3172,4125,4217,4241` call `ops::MoE::addExpertLoad(graph, staging, arena, ...)` →
  `MoE.cpp:708` dispatches the `moe_expert_load` GPU kernel → `gguf_repack.metal:224-240` calls
  `gguf_repack_group(...)` to write the 3 arena planes. This is the "copy" — a layout/quant-field transform,
  not a memcpy. Prior work already recorded this at `spec/ideas-25tps/README.md:24`: "No CPU copy
  (staging→arena is a GPU kernel) … ~5% max".

## The three contrarian questions
1. **What must be true for L23 to reach 24.4?** It would have to change bytes/token (472.6), τ (2.055),
   page-cache fraction f (0.301), SSD rate R (4.84), or hide most of fixed G (32.73 ms/cycle).
   It changes none of them. At most it deletes the repack kernel (2.59 ms/cycle, `FACTS.md:44`).
2. **Which FACTS number makes it impossible?** `FACTS.md:33`: ≤185 MB/token needed; L23 leaves 472.6 untouched.
   Also `FACTS.md:139`: hiding *all* fixed time gives only 14.7 tok/s — even the theoretical ceiling of every
   "fixed-time" lever is 14.7, and L23 can only remove a slice of G, not hide it.
3. **Angle everyone missed?** The premise is false — reads are already direct-to-shared-Metal. And the only
   thing that could actually be removed (repack) is a *format transform*: skipping it means either changing the
   on-disk quant format (banned: `spec.md:28-29`, "no quantisation or compression format change") or rewriting
   the matvec to consume native GGUF layout, which risks changing FP accumulation order (not bit-exact).

## Gain arithmetic (all numbers from FACTS.md, labeled)
- Strict bound: remove repack only = 2.59 ms/cycle (`FACTS.md:44`, **@15GB**; `FACTS.md:48` says no 10.7 GB
  bucket ledger exists — NOT FOUND). 2.59/32.73 = 7.9% of G. Interpolating 12.19 → 14.7 (h=1,
  `FACTS.md:139`): 12.19 + 0.079·2.51 = **12.39 tok/s** (DERIVED).
- Generous (wrong but upper) bound: also zero the 10.78 ms "host staging" (`FACTS.md:46`) = 13.37 ms off G
  = 40.9% of G → 12.19 + 0.409·2.51 = **13.22 tok/s** (DERIVED). But `reconcile.md:16` defines that bucket as
  "BLK `work_ms` minus RD `read_ms`" = host bookkeeping, **not** a staging memcpy: freeing the staging buffer
  does not remove it. So 12.39 is the honest bound.
- Memory angle: staging = 0.220 GB (`FACTS.md:55`). If fully reclaimed to the arena: 220/2.006 ≈ 110 slots
  on 2362 (+4.7%) (DERIVED). Cache curve (`FACTS.md:91`: LRU@2362=53.0%, =Belady@2362=74.2% at LRU@4464)
  gives ≈0.0101 pt/slot → ≈+1.1 pt hit (DERIVED, linear; cliff at ~2064 pairs/cycle makes this optimistic).
  Miss 48.0→46.9% → reads/token 196.5→192.0 → bytes/token 472.6→461.8 (−10.8 MB); at
  0.142 ms/MB (`FACTS.md:24`) that is −1.53 ms/token → **12.45 tok/s** (DERIVED). But the staging is the
  in-flight read destination and read-ahead sink (`ExpertStore.cpp:1085,3703`), so it cannot be fully removed;
  D05/D06 (`72…/tasks.md:26-37`) show reserve reclaim is inert (footprint noise, tok/s inside spread).
- Combined optimistic L23 ceiling ≈ **12.5–13.2 tok/s**, ~4–8% of the +12.2 tok/s needed.

---

### IDEA 1 — Close L23: reclassify "direct-to-Metal reads" as ALREADY SHIPPED
- lens / stance: L23 / contrarian (frame kill).
- mechanism: No code change. Record in PLAN-2X that `pread` already targets an
  MTLResourceStorageModeShared Metal buffer (`ExpertStore.cpp:3910,1875`; `WeightSource.cpp:33`;
  `MetalBackend.mm:1035-1036`); the only remaining staging cost is the `moe_expert_load` GPU repack, a
  layout transform (`gguf_repack.metal:224-240`). Do not fund a "remove the staging copy" stage.
- exact because: no output changes (no change at all).
- memory delta: 0 MB.
- gain arithmetic: 0 tok/s from the classifier itself; if one insisted on implementing it, strict ceiling
  +0.20 tok/s (12.39 vs 12.19, DERIVED above). `FACTS.md:33,44,139`.
- dead-list check: idea 20 "missing-33ms" `spec/ideas-25tps/README.md:24` is DONE with exactly this finding
  ("No CPU copy … ~5% max"). No changed condition exists — re-proposal is dead on arrival.
- cheapest offline test: the grep above (already run); zero model load, zero build.
- confidence: **high** — the source is unambiguous.

### IDEA 2 — Per-arrival repack: dispatch `moe_expert_load` on read completion (only non-trivial L23 remnant)
- lens / stance: L23 / contrarian (smallest surviving angle, with its ceiling exposed).
- mechanism: Instead of one batched `addExpertLoad` after the round's reads (`ExpertStore.cpp:4125,4217`),
  enqueue the repack of each expert into its arena slot as that expert's `pread` completes, into a shared
  MTLResourceStorageModeShared buffer (which already exists). Fixed combine order by slot id, so the
  resident set and matvec order are unchanged. This is an overlap idea (L18/L20), not a byte saving.
- exact because: repack only moves quantized fields into planes; slot identity and values are unchanged,
  so the matvec consumes the same weights. No skip, no requantisation, no order change.
- memory delta: 0 MB (uses the existing 0.220 GB staging; no new buffers).
- gain arithmetic: at most 2.59 ms/cycle of GPU repack hidden (`FACTS.md:44`, @15GB) → +0.20 tok/s
  strict bound (DERIVED). Even fully hidden, FACTS §Frame h=1 cap is 14.7 tok/s (`FACTS.md:139`), so this
  alone cannot exceed ~12.4. It is byte-neutral, so `FACTS.md:33` (≤185 MB/token) is untouched.
- dead-list check: closest is idea 20 / "missing-33ms" (`README.md:24`, ~5% max) and D30
  (`72…/tasks.md:30-33`: hit +5 pt, tok/s flat — "host stage not bottleneck"). Changed condition: none;
  this only overlaps GPU work under an already-long 65.80 ms demand wait (`FACTS.md:42`), so it is a
  different mechanism but still capped at the 2.59 ms bucket. Also note R7 file-backed arena
  (`69…/implementation_notes.md:236-270`) is banned, so no mmap/zero-copy variant is allowed.
- cheapest offline test: from `SPLASH_EXPERT_SLOT_TRACE` (`ExpertStore.cpp:1880-1887`) compute the gap
  between each `read_finish` and the round's repack dispatch; if repack is already dispatch-adjacent to the
  last read, there is no slack to hide and the idea is dead without a model load. Also static-check that
  `moe_expert_load` writes identical planes regardless of dispatch granularity (no FP math in it).
- confidence: **low** — exact, but the upside (~0.2 tok/s) is inside the ±0.2–1.0 cross-run spread
  (`FACTS.md:12`) and the per-arrival dispatch adds host work to a bucket already measured non-limiting.

## Bottom line
Do not spend a stage on L23. Reads are already direct-to-Metal; the remaining repack is a bit-exact format
transform worth ~0.2 tok/s, and the 220 MB staging is a read destination that cannot be freely reclaimed.
Every path through L23 leaves the 472.6 MB/token problem (`FACTS.md:33`) completely untouched.
