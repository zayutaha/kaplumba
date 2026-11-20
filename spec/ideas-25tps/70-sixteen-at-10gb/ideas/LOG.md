# Idea-only agent reports — spec 70 (2026-11-20)

Context: 20 read-only `explore` agents, each on a disjoint topic, launched after all implementation work was
stopped (see implementation_notes.md "STOP of all implementation agents"). Hard rules given to every agent:
read-only; no shell/build/model/GPU; no file edits or commits; no new/external hardware; no higher memory
footprint; no KV quantisation; no quality loss; no Python in engine code. Final response only.

This file logs their proposals **verbatim or near-verbatim**, before coordinator curation. A ranked/shortlisted
version will be written to `SHORTLIST.md` after all 20 report. Nothing here is verified or approved.

---

## 1/20 — SSD pipeline (agent ses_e0739970dffeAEpf8F8ZZk2Icq)

Prior negatives explicitly excluded: spec 49 reader-count sweeps, deeper lookahead, demand-first priority,
page-cache L2; spec 69 `SPLASH_PACKED_MERGE` and replacement-policy sweeps; splash-overlap-expert-wait
per-arrival compute (each extra host step costs ~3.5 ms/cycle).

**Idea 1 — Per-lookahead-depth "need-by" deadlines instead of flat 100 ms speculative deadline.**
Attach a deadline derived from lookahead depth (`now + (depth+1) × per-layer budget + margin`) in
`SsdReadRequests.hpp:17-18,26-27,46-53`; at admission (`SsdReaders.cpp:583-597,599-617`) drop a speculative
task when `now + bytes/4.3 GB/s >= deadline`. Frees in-flight bytes before the demand wait. Gain GUESS
+2–5% tg/s; DERIVED ceiling ~11% off a 33 ms wait (32% of wait bytes speculative). Risk: premature expiry
turns spec hits into demand reads. Falsify offline: extend `ssd_readers_test.cpp` with scripted deadlines;
replay spec 41/ssd-fill-gaps traces to count admitted-spec-with-<1 ms-left.

**Idea 2 — Promote queued speculative tasks to Demand on routing instead of cancel/re-read.**
`ExpertStore.cpp:2011-2018,3447-3450` cancels unstarted spec pieces; add `promoteScheduled()` beside
`cancelScheduled()` (`SsdReaders.cpp:246-282`), re-keying extent to Priority::Demand with a 30 s deadline.
Gain GUESS ≤1 tok/s; DERIVED ~25 MB/token of 452 (spec 41: 7.9% predicted-but-late, 38% never started,
12% read twice). Risk: re-keying two sets under mutex vs reader `wait_until`; race with halt(). Falsify:
scripted mixed-queue unit test + CPU replay of spec 41 captures.

**Idea 3 — Apply piece-size caps to the GGUF read path (today only packed).**
`SPLASH_SPEC_PIECE_BYTES`/`SPLASH_DEMAND_PIECE_BYTES` consumed only in packed `emitPacked`
(`ExpertStore.cpp:1766-1772`); non-packed path emits up to 4 MiB at `:1823-1826,2962`. Route both through
`splitReadPieces(..., kPageBytes)`. Gain GUESS 0–3%. Risk: more syscalls may hurt. Falsify: extend
`packed_merge_test.cpp:129-149` + F_NOCACHE pread microbench (no model).

**Idea 4 — Caller assist demand-only during `finish(demand)`.**
`finishScheduledWithCaller()` (`SsdReaders.cpp:316-346,464-501,583-633`) yields to other batches' spec work,
so the demand waiter can dispatch spec first. Flag to claim only own batch tasks. Gain GUESS 0–2%
(variance). Risk: losing the 33rd worker may slow completion. Falsify: two-batch unit test with blocking fake task.

---

## 2/20 — Verify acceptance (agent ses_e073907ceffetr1jn4oJrywpTC)

Excluded: presence calibration, bonus-seed (+0.1%), learned proofreader (NO-GO), unconditional tree/free-rider
branches. Context: T7 τ(k=8,W=8)=3.14 vs oracle 4.23.

**Idea 1 — Spend siblings by accepted mass at that position, not uniformly.**
`vocabulary_draw` already computes target weights over all 16 candidates (`sampling.metal:747-775`).
Compute accepted mass A_i = Σ_c min(q_c, p_c/kept_mass) and make siblings-per-position increasing in A_i.
RRSw is exact for any data-dependent k chosen from true p/q at the verified row. Gain GUESS; ceiling is
part of 3.14→4.23. Risk: p for positions > first divergence not in dataset. Falsify offline with T7 script.

**Idea 2 — Repair blind draft tail with drafter's 16×16 edge table after a non-top-1 sibling is accepted.**
`draft_select_dflash` scores with edge table indexed by predecessor candidate index (`sampling.metal:1354-1389`).
After accepting sibling s at position i, reselect i+1 using edge row s and write q' so acceptance stays exact —
one corrected chain rather than a full branch tree. Headroom: conditional acceptance at positions 5-7 only
60.9–67.5%. Risk: target row at i+1 computed with old prefix; needs its own target rows (tree-verify cost).
Falsify from `draft_reference.bin`: count non-top-1 acceptances and conditional acceptance by predecessor.

**Idea 3 — Value a verify row by the correction token it yields, not only accept probability.**
A rejected row still commits one token; a1 is 0.685 after full rejection vs 0.751 after acceptance, 36.8%
of cycles. Add a second fitted term to row selection (`VerifyBudget.hpp:8-16,79-92`, `sampling.metal:1532-1610`)
for expected next-cycle a1. Gain GUESS small. Risk: leakage; stopping-time property must survive. Falsify by
replaying T7 dataset with `survival + w·Δa1` sweep.

**Idea 4 — Per-position q rescaling from online labels, written as the true proposal.**
Fit q̃_i ∝ q_i^β_pos from `VerifyBudget::observe` labels (`VerifyBudget.hpp:152-157`), apply before
`draft_select_dflash`, write q̃ to `q_probs` so draw and acceptance use the same distribution (exactness
invariant from spec 44). Not the killed presence-alignment. Gain GUESS small (aligned-q moved τ only +0.6%).
Falsify offline by sweeping β∈{0.6,0.8,1,1.2,1.5} on spec-68 dump.

Recommended order from agent: Idea 1 → 2 → 3/4.

---

## 3/20 — Prefill / TTFT (agent ses_e07383b96ffeQu9tuKC3xlERpw)

Excluded what specs 49/52/58/65 mined (expert-major shape, 2048×3 chunks, merged tiling, carry-ahead,
PLE staging, LIVE_LAST, GDN/indexer tiles, ANE).

**Idea 1 — Choose (ARENA_ROWS, GROUP_CHUNKS) to minimise lent scratch bytes.**
At 10.7 GB arena ~4.2 GB/2281 slots; prefill scratch lent from arenas costs resident experts.
`Runtime::sizePrefill` fixes chunks = ceil(rows/cap), sizedRows from `SPLASH_PREFILL_ARENA_ROWS`
(`Runtime.cpp:657-695`, `RuntimeArenas.hpp:112-127,171-184`). Pick geometry minimising total scratch;
each group chunk fixed scratch ~129 MB (spec 49). Keep every chunk ≥256 rows for bit-identity.
Falsify with CPU-only arithmetic harness over `prefillArenaBytes` + `qwenTargetScratchBytes`.

**Idea 2 — Pin a command's resident experts so small-arena eviction can't force duplicate reads.**
`planSubsets` snapshots residency at subset 0 (`ExpertStore.cpp:3565-3592`), `subsetTiles` refreshes because
earlier claims evict resident slots (`:3595-3619`). At 2281 slots this is likely; reserve the few resident
slots for command duration (zero new memory). Gain GUESS 0–~1 extra read ×2.08 MB. Risk: fewer free slots
for missing claims. Falsify: tiny-slot-table unit test counting staged reads.

**Idea 3 — Cross-turn follow-ups: resolve history KV from hot block cache instead of always streaming.**
`SpilledKvReads` has cache mode (decode) and stream mode (prefill), mutually exclusive
(`SpilledKvReads.cpp:10-20,33-58`; `Runtime.cpp:1333-1369`). Follow-ups re-stream whole shared-prefix history
from SSD despite previous turn's KV pages resident. Hybrid: resolve cache-resident pages from `blockCache`,
stream only misses. Gain GUESS; spec 49 measured 7.15 GB/~1.1 s SSD floor for a 40-token follow-up.
Risk: stream stages contiguous page runs; per-page hits break that model. Falsify: fake-cache/fake-stream
unit test + CPU count of resident history pages.

**Idea 4 — Skip last-layer cross-block read-ahead for non-final prefill rows.**
Specs 52/58 restricted layer-47 routing to each sequence's last row but still read ahead blindly
(`ExpertStore.cpp:447-457,3520-3545`). One layer's staged set ~885 MB. Suppress last block's cross-block
read-ahead for final layer. Gain GUESS ~0.14 s. Risk: last token must still be correct. Falsify: CPU replay
of subset plan with last block's planAhead disabled.

---

## 4/20 — Cache replacement (agent ses_e07395d87ffeobYN8zAc0ryLr8)

Premise corrections: config is one pool per expert-layout, 7 layouts; "2,362 shared slots" is their sum
(`ExpertStore.cpp:683-703`, `r29_slot_table_gate.cpp:30-40`). Read-ahead does NOT compete for arena slots via
reads (separate `Places`, no LRFU vote; only candidate reservations at `ExpertStore.cpp:2590-2644`).
Calibration from spec 69 T2: 24 hit-points ≈ 197 MB/token ≈ 5.8 tok/s ⇒ ~0.2 tok/s per hit-point; need
>10 hit-points to ship. LRU 53.0% vs Belady 74.2% at 2,362 slots.

1. **Cycle-phase victim predictor** — replace `lowestScore()` (`SlotRecycler.cpp:129-142`) with causal
   next-use estimate `lastLoad_[slot] + P` routes (P≈48–53 reuse period); evict largest predicted next use.
   Untried (prior tests used actual next-use in horizon, LRFU/ARC/frequency). GUESS; ~10pp of Belady gap ≈
   +2 tok/s. Risk: weak periodicity, wrong P degenerates to keep-oldest. Falsify: extend `bench/sim_policy.py`
   on 28,416-event trace at 2,362 slots, sweep P∈{24,48,53,96,144}, require >56%; sabotage P=1 must collapse
   to ≤53.5%.
2. **Refill-cost-weighted victim** — evict lowest `score/refill_cost` using packed-index contiguity +
   OS page-cache residency; host array ~76 KB. Gain DERIVED metric, GUESS magnitude. Falsify: offline replay
   with fixed cost oracle simulating 4 GB page cache; require ≥5% fewer cold bytes; invert weights must rise ≥5%.
3. **Dynamic per-layout slot rebalancing at fixed total bytes** — controller shifts slots between 7 recyclers
   using `growResident`/`shrinkResident` (`ExpertStore.hpp:244-256`); keep per-pool floors
   (`ExpertStore.cpp:716-723`). Honest ceiling small: spec 28 greedy got +2.2% at 4,464 slots, below its +5% gate.
   Falsify: compute oracle static layout split at 2,362 with `r29_slot_table_gate.cpp:42-80`; kill if <2%.
4. **Candidate-lease budget** — cap concurrent read-ahead candidate leases at f×slots (f≈0.05–0.1), demand
   always wins; at 2,736 isolated slots leasing hit all 46 slots of a pool (spec 69 notes:353-355). GUESS ~0 in
   1-row decode, large under wide verify. Falsify: `SPLASH_EXPERT_SLOT_TRACE` count peak concurrent
   `lease_acquire`−`lease_release` per route; kill if peak <0.2×2,362.
5. **Soft per-layer victim weighting** — static per-block weight on victim score, distinct from hard caps
   (which lose 4.8pp at 2,362) and router-score victims (52.2–52.9%). GUESS small. Falsify: offline sim with
   spec 28 weight vector; require >55%; inverted weights must drop below 53%.

All footprint-neutral and exactness-preserving. No builds/runs performed.

---

## 5/20 — CPU/GPU co-scheduling (agent ses_e0737d6d4ffedzqvXO7wWSB3t2)
Ledger: ~109 ms cycle = ~40 ms GPU + ~68 ms host window, but only 0.43 ms route + 0.18 ms pre-staging +
0.16 ms post-staging are un-overlapped; honest ceiling a few percent.
1. Host-step runner thread → 2–4 thread dependency-aware pool (`MetalBackend.mm:692-798,1266,1311`); GUESS
   1–3%, ceiling 5.3%; must classify store-touching vs pure-planning steps or mutex contention/order breaks.
   Falsify: CPU unit test with 48 no-op closures and fake events, 1 vs 4 threads.
2. Pull predictor scoring off load() onto idle cores (`ExpertPredictor.cpp:306-343`, `ExpertStore.cpp:3351-3371`);
   GUESS 0–4% but likely DEAD (both predictors opt-in flags probably unset in launcher). Falsify: grep launcher
   first, then CPU microbench over 96 synthetic rows.
3. Background engine finalize bookkeeping (`Engine.cpp:2384-2546`); ceiling 2.1% — below 5% gate.
4. Replace stage() yield-spin with event wait + plan next block on freed core; GUESS ≤1–2%, high risk
   (read-ahead knobs exhausted). 5. Background addGroup packing; ceiling 0.16% — pre-killed.

## 6/20 — File cache (agent ses_e0737a872ffePYsR1Cozl8pF1T)
Correction: spec 69's first "no gain" was invalid (binary lacked flags); controlled A/B gave +1.7 tok/s.
1. Demand reads bypass page cache (F_NOCACHE), only speculative warms it (`ExpertStore.cpp:1874`,
   `WeightSource.cpp:118-127,153-166`); GUESS +0.5–1.5 tok/s. Falsify: offline cache replay + C mincore harness.
2. **Rebuild experts.bin expert-major so SPLASH_PACKED_MERGE can engage** (`PackedMerge.hpp:60-80`;
   rebuild script writes projection-major, so merge never fires). GUESS +5–15% tok/s. Falsify: parse all
   73,728 .idx entries, count page-local gate/up/down now vs proposed; preadv microbench.
3. F_RDADVISE to warm pages without staging copy; GUESS modest, likely null.
4. Align the unaligned F_NOCACHE fallback (`GgufPreparation.cpp:319-340`, `ExpertStore.cpp:1913-1916`);
   removes silent cache pollution, GUESS <2%.
5. Direct preadv into arena image if byte layouts match; high risk, needs byte-equality proof.

## 7/20 — MoE math (agent ses_e07388198ffeTs6ifwq6NftwzK)
1. Drop rejected draft rows from moe_combine (`moe.metal:451-476`, `MoE.cpp:611-615`): 5/8 of combine rows
   skipped at fixed3; GUESS 0.1–0.15 ms/cycle (~0.3%). 2. Compact accepted rows across lanes into fewer
   shared-expert tiles (4→2 tiles at 3/8 acceptance); GUESS up to 25% of shared time but high bitwise risk
   (`moe_expert_slab.h:16-26`). 3. Fold moe_prepare_table16 into gate/up epilogue; GUESS 0.05–0.2 ms.
4. Bring prefill pair-dequant trick to decode; likely <5% MoE. 5. Store packed experts in kernel plane layout
   to kill load-time repack (1.6–2.2 ms/cycle ceiling); high format-change risk.

## 8/20 — GDN state (agent ses_e0738caccffePO5mP2cRpHy1ZA)
Invariant: one HeadDim² cell per (lane,layer,head), ~151 MB/layer fp32, state traffic already 1 read+1 write;
rejected rows already not folded.
1. Skip state-cell store when pendingRows==0 (`gdn.metal:175-184,246-248`): DERIVED ~151 MB/lane skipped
   on one step/request; GUESS sub-1% tok/s. LOW risk. Falsify: poison parity cells in gdn_decode_metal_test.
2. Fold always-retained row 0 into committed state, pending=retained−1; DERIVED 12.5–100% of fold arithmetic,
   GUESS 0–2%; MEDIUM-HIGH risk (committed-position definition changes).
3. One GDN cell per lane, in-place fold: DERIVED −151 MB/lane recurrent, but HIGH risk (parity invariant).
4. Bound GDN phase B by verifyRows (`gdn.metal:106-174,249-281`): DERIVED (8−R)/8 work; GUESS 1–4%;
   must write finite placeholders for skipped rows.

## 9/20 — Memory layout (agent ses_e0738620fffemAEMtIipkXtvrN)
10.7 GB config: arena 4.24 GB, fixed 6.46 GB, peak 10.70 GB, 10.6 tok/s; frozen 9200M: 15.65 GB, 12.3 tok/s;
slope +0.33 tok/s/GB; I/O is the whole difference.
1. **Wire released-prefill headroom past the configured-limit min** (`RuntimeResources.mm:1347-1361`):
   `min(18.75 GB, configured==hardBudget, hardBudget+released)` neutralizes +released; fix during decode
   transition only. DERIVED +0.15–0.3 tok/s. Cheap CPU arithmetic test.
2. Dedupe expert reads within a verify cycle (`ExpertStore.cpp:1875-1900,3137-3172`); GUESS +0.5–0.7 tok/s
   if 25% duplicates. Falsify: count duplicates in SPLASH_EXPERT_SLOT_TRACE.
3. Bank fixed-side savings into arena plan at same footprint; GUESS +0.1–0.17 tok/s.
4. Pack 9 projection/plane regions with one alignment (`ExpertStore.cpp:517,3888,4421-4428`); GUESS 5–15%
   arena → +0.07–0.23 tok/s. Falsify: CPU arithmetic on real .idx metadata.
5. Shrink decode staging to high-water and lend rest to arena; tens of MB, negligible direct gain.

## 10/20 — Sampler exact (agent ses_e07380a8bffeRTmVkjp36S780W)
1. Replace iterative full-vocab search+draw with single-pass ranked top-K list + 16 draft candidates
   (`sampling.metal:408-650,701-836`); GUESS 0.5–2%; must preserve exact reduction order and tie order.
2. Fold draft_verify_rows into draft_select_dflash (−1 launch); GUESS <0.2 ms.
3. Sparse penalty-word dispatch over history tokens only (`Sampling.cpp:99-129`); GUESS <0.5%.
4. Fuse greedy argmax pair into one kernel; only helps temperature-0.
5. Under adaptive rows, sample/accept only R rows that can be retained; GUESS large when R small, but
   conditional on adaptive sampled rows being enabled. CPU simulation can prove output identity.

## 11/20 — Host overhead (agent ses_e073748e4ffeivwyJ5RHeMh6f0)
1. Replace sort-based allocation dedupe in prepare() with generation stamp (`MetalBackend.mm:1193-1212`):
   O(D·B log) + refcount churn removed; GUESS tens–hundreds of µs/step. Microbench 16k synthetic pointers.
2. Memoize pipeline lookup; hoist double getenv at submit (`MetalBackend.mm:1184-1185,2331`); GUESS 50–150 ns×D.
3. Intern pipeline names / arena binding storage to cut ~1600 allocations per step; GUESS 5–30 µs.
4. /status snapshot sorts four 4096-windows fully per poll (`Status.hpp:238-247`); use nth_element; GUESS
   100–500 µs/poll. 5. alignas(64) SsdReaders next_/done_ to kill cache-line ping-pong (`SsdReaders.hpp:164`);
   sub-µs/task.

## 12/20 — Prior negatives mining (agent ses_e0736f502ffdhz5tDTG4t9G0U3)
1. Reserve a prefill-proof decode slot set (~5–10% per layer; prefill claims vote=false → unscored → first
   victims). GUESS +2–4% sustained; ceiling bounded by T14's −6.9 pt first-64 gap. Falsify: replay spec 69
   28,416-event routes.jsonl with reserved-set recycler; require ≥3 pt kept-hit rise.
2. **Choose verify width W to minimise ms/emitted token** using T(W)=62.35+21.95W and τ(W) from T7;
   DERIVED ~20% on low-α cycles, whole-run GUESS +3–8%. Falsify offline on spec-68 dataset with ≥3% median
   ms/token drop.
3. CPU stragglers into existing slot with no new GPU event/scratch (spec 15 gate ≤0.5 ms/expert never measured;
   spec 58 proved bitwise CPU bf16 matmul but 1.4–1.6 TFLOPS). Falsify: CPU microbench at M4/K2560/N640.
4. Cap page-cache admission to hot reusable set (0.5–1 GB) instead of unbounded; DERIVED ceiling +1.7 tok/s,
   GUESS +0.3–0.8 beyond unbounded. Falsify: trace replay with capacities 0.25/0.5/1/2/4 GB; confirm the
   knob exists in the binary with `strings | grep SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES`.

## 13/20 — Dense kernels other (agent ses_e0738a908ffewSkAXB10XfA64r)
Already killed here: launch fusion (T16), new Q8_0 prepack (already de-interleaved), register-vs-staged retune,
reduction/epilogue fusion (already last-arriver).
1. Decode-side N8/N16 one-simdgroup staged tile for narrow q8_0 (`gguf_linear.metal:149-196,375-419`);
   prefill measured 11–17% faster on 320×10240; GUESS 1–2 ms/cycle but unverified.
2. Consume GPU-resident verifyRows inside dense projections to skip unused lanes; DERIVED upper bound from
   existing verify_rows trace — if ~100% at max, dead. CPU kill test.
3. Interleave gate/up fp32 partials for coalesced split reduction; GUESS small.
4. Re-test 8 vs 16 split count on hyper-connection q8_0 under SPLASH_SPLIT_INVARIANT; DERIVED 0.2–0.5 ms
   (freebuff) vs 11–17% (in-tree comment) — conflict needs measurement; not bit-identical by default.

## 14/20 — Cross-layer pipeline (agent ses_e0736c188ffe5jIjry4DXxEy0c)
Measured headroom only ~3–6 ms/cycle of 109 ms; device idle only during SSD waits.
1. GPU-side MTLSharedEvent for demand-read completion instead of host finish() wait
   (`ExpertStore.cpp:2124,2172`, `CommandGraph.hpp:89-91`); DERIVED ceiling 3.5 ms = 3.2%, GUESS 3–5%.
2. Dual queue for provisional L+1 chain; GUESS 0–4%, static check says dependency edge unchanged → likely dead.
3. Pull shared-expert slices into layer L resident pass; ceiling ~2 ms = 1.8%, below gate; static placement check.
4. Coalesce two adjacent per-layer host steps; ceiling 3.5+2.3 ms ≈ 5.3%, GUESS 2–3%.
Already killed: pre-read planning, early spec submit, deep lookahead, per-expert arrival gating, reader knobs.

---

## 15/20 — Routing prediction (agent ses_e07392ae7ffeHbXd3vkCchV4eY)
Framing: 4950M is SSD-bound (452 MB/token, 195 reads, 4.4 GB/s) with 21-pp Belady headroom; but spec 38
found cutting 14 MB/token unused prefetch did NOT move tg/s at 8 GB — all ideas must be gated on 4950M.
1. Router-score-margin tie-break inside fixed prefetch cap (`ExpertStore.cpp:2225-2252,2146,3517`; scores at
   `:1178,3330`, `MoE.cpp:679-694`): sort by (Σweight, min score margin) for the 6th slot; issued count stays 6.
   GUESS +1–3 pp precision → <+0.2 tok/s; honest ceiling small. Falsify: replay SPLASH_PRECISE_TRACE cap4
   records (parser `~/.kaplumba/scratch/r38/ptparse.py`), require ≥5 pp at fixed issued count.
2. Candidate-probability-weighted next-cycle anchor seeding from 7×16 q via TokenExpertTable
   (`ExpertStore.cpp:3189-3284`, `DraftSelector.hpp:32`); spec 44 bound ≤8.8% of draft-row misses → GUESS
   +0.1–0.3 tok/s; spec 11/44 killed variants. Falsify: dataset coverage of actual next anchor in top-2/4.
3. Raw-logit-margin calibration of verify survival (`VerifyBudget.cpp:126-140`, `sampling.metal:1557-1592`);
   GUESS −0.1 to +0.2 tok/s, may reduce τ. Falsify: bucket acceptance by (confidence, logit gap); <3 pp lift → kill.
4. Confidence-gated choice between chain vs baseline next-block predictor (`ExpertStore.cpp:2391-2409`,
   `Runtime.cpp:3076-3078`); GUESS +0.1–0.4 tok/s. Falsify: spec 38 cap3 P/X records, chain advantage ≤2 pp → kill.

---

## 16/20 — Reference mining (agent ses_e07372159ffeP7oAv68LtP6ra7)
Verified present: reference/llama.cpp, reference/exllamav3, reference/omlx. Absent: ik_llama.cpp, vLLM, ishizuki.
Excluded six known negatives. Splash decode is dispatch-bound (~111 dense q8_0 dispatches/cycle, 5.55 ms).
1. Cap threadgroups at one co-resident wave + grid-stride over output tiles (exllamav3 exl3_gemv.cu:58-61,
   :168-169; kernel .cuh:295). GUESS; only tail-wave savings here. Falsify: gguf-projection-benchmark A/B,
   >5% per dispatch. 2. Single-dispatch online-softmax decode attention with GQA inside threadgroup
   (omlx sdpa_decode_kernels.h:69-129, sdpa_decode.cpp:242-243,386-395) — removes ≥1 dispatch/layer;
   bit-identity NOT guaranteed (merge order differs), needs exactness test. 3. llama.cpp graph-level fusion of
   small op chains (ggml-metal-fusion.cpp:712-787,226-281): NORM/NORM_MUL_ADD, ADD_CHAIN, TOPK_MOE,
   MOE_REDUCE, MUL_MAT_ADD, GDN+CPY — reduction fusions change summation order, restrict to elementwise/norm.
4. Methodology: cold-autotune with L2-thrash buffer before every timed sample (exllamav3 coop_autotune.cu:329-339,
   402-412) to prevent false A/B results. Adopt for all future measurements.

---

## 17/20 — Idle refill (agent ses_e073695feffeGatpOSRPBbWzd1)
Confirmed R0 gap real (−6.9 pt), protect-only dead. Caveat: idle release returns arena and resets recycler
(`ExpertStore.hpp:50-53`, `ExpertStore.cpp:4283-4305`, `NativeRuntime.cpp:129-141`), so refill must fit inside
typing gap or hook `restore()`.
1. **RECOMMENDED: bounded vote-and-fill idle refill** — harvest fixed top-N keys from in-memory LRFU scores,
   read them via speculative path into staging (`ExpertStore.cpp:2932-2996`), repack into FREE slots only,
   `touch(vote=true)` so next prefill's unscored keys become victims; cancel queued pieces at new prompt.
   GUESS; ceiling closing half the −6.9 pt gap ≈ 4–8% fewer SSD bytes in first 64 tokens only. Risk: next
   prefill's lendSlots drops slots again; in-flight reads un-cancellable; TTFT guardrail. Falsify: CPU
   slot-recycler simulation prefill→decode→refill→prefill→first64; sabotage disjoint key set must show no gain.
2. Staging-only prefetch, no slot claims: low gain (prefetch can't raise kept-hit).
3. Burst at restoreLentSlots(): same ceiling, high TTFT risk (on critical path) unless async.
4. Re-seed LRFU scores without I/O: protect-only in disguise, R0 already killed it.

---

## 18/20 — Metal backend (agent ses_e0737789effer8kUGIddbWQkdJ)
Ground truth: one command graph/cycle (~974 dispatches, ~48 host steps), 2.26 ms finalize→submit gap,
3.5 ms pickup+signal + 2.3 ms gap prize, partly hidden by Awake spin. ANE fences prefill-only. Shared-event
pairs are a correctness guard (late GPU signal hazard, `MetalBackend.mm:524-528`) — do not reuse across commands.
1. One persistent GPU spin per command instead of one per Awake host step (`MetalBackend.mm:1251-1257,1335-1347`):
   DERIVED ~47 fewer commits+launches; GUESS 0.2–0.8 ms/cycle (0.2–0.8%). Risk: one GPU thread held whole
   command; halt paths must raise sentinel. Falsify with tiny dummy graph + instrumentation launch counter.
   Cheaper alternative (#4): spin only on first step of cycle.
2. Remove device-memory query from ticket release (`MetalBackend.mm:919-920,391-395`): one potentially
   synchronising call per cycle; GUESS 0–0.15 ms. Falsify: time currentAllocatedSize in-flight vs idle.
3. Integer pipeline handles + skip redundant setComputePipelineState (`MetalBackend.mm:1184-1185,1755`):
   DERIVED ~800–900 redundant state sets/cycle, GUESS 0.05–0.3 ms. Falsify: CPU test on synthetic
   1000-dispatch/20-pipeline list; sabotage with 21 changes.
4. Spin opt-in per step (see #1 alternative); GUESS 0.2–0.6 ms, can be negative if a later step idles.
Rejected: MTLFence, shared-event reuse, merging draft/target submits.

---

## 19/20 — Lane scheduling (agent ses_e07365d85ffeDEjB0mvnxda8cU)
Facts: splash-chat already sets KEEP_LANE=1, IDLE_REPLAY=1, DRAFT_MATCH_SAMPLER=1, VERIFY_ADAPTIVE_SAMPLED=1,
TYPEAHEAD+SPLIT_INVARIANT; adaptive sampled stack measured +15%. Greedy auto was NOT target-exact (token 108).
1. Put sibling candidates into the 3 idle lanes (exact multi-candidate verify with RRSw + tree mask): DERIVED
   τ 1.95→3.14 (+61%) but GUESS +0..+2 tok/s live since T(W=8) must stay ≤196 ms; GDN per-branch state and
   expert-union bytes are the risks. Falsify offline: count distinct (block,expert) pairs vs W.
2. Turn on sequential stopping rule for sampled lanes (exact row trimming): `VERIFY_SEQUENTIAL_SAMPLED` not set;
   low-confidence cycles drop to ~2 rows; GUESS, no A/B at 10.7 GB. Falsify: replay stored confidences+labels
   through both policies, compute E[rows], E[accepted], distinct experts; kill if no dominance.
3. Typeahead commits the template suffix so Enter has zero remainder (now exact under SPLIT_INVARIANT):
   capped by measured +150 ms follow-up TTFT at remainder 5 (spec 59 T4p). Falsify: tokenization-only prefix
   check — no model.
4. IDLE_REPLAY on spare lane with shadow checkpoints; GUESS, TTFT contention risk. Falsify: replay counters
   and check previous-turn overlap (spec 45 R0 gate).
5. Retire lane on exact position so KEEP_LANE aux copy vanishes; sub-percent, stackable. Falsify: existing
   SPLASH_KEEP_LANE_AUX_COPY=0 toggle in headless state-storage test.

---

## 20/20 — Verify attention (agent ses_e0738ecf6ffepJz5dDtt0TUmlm)
1. Per-lane partial stride instead of plan-wide max (`PagedAttention.cpp:552-554`, `PagedAttention.hpp:143-147`):
   ragged batch 515-token lane uses 32 splits at stride 128 → 4× dead partial bytes. DERIVED 4× fewer partial
   bytes; GUESS 10–25% of verify-attention bucket (1.01 ms/cycle, 62 dispatches). Bit-identical if split order
   unchanged. Falsify: attention-variants fp64 digest equality on ragged histories.
2. Fold verify KV-store into QKV projection (`PagedAttention.cpp:401-407,557-560`, `paged_attention_store.metal:5-37`):
   remove one dispatch/layer (12/cycle) and staging write+read; store ~0.0508 ms/cycle. GUESS 0.05–0.15 ms.
3. Page-uniform mask fast path for windowed layers (`paged_attention_tile.h:202-224`): hoist predicate,
   skip per-token compares on interior pages; GUESS 5–15% of windowed kernel. Falsify: existing fp64 window test.
4. Scale draft-attention splits to live ring tiles (4 compiled splits, `ExecutionGeometry.h:29`,
   `draft.metal:151-205`): GUESS 10–20% at short contexts; keep tile→split mapping for identical reduction order.
5. Cut lookahead's cross-layer attention to one row per lane (`Qwen4ExpTarget.cpp:668-701,711-754`):
   DERIVED 8× fewer rows through chain mix/combine; affects only prefetch decisions, never exact output.

=== ALL 20 IDEA REPORTS LOGGED ===
