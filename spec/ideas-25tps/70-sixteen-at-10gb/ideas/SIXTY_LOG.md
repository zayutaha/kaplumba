# 60 kill-test agent reports — spec 71 (2026-11-20)

One read-only `explore` agent per idea from SIXTY.md (D01–D30 decode, P01–P30 prefill).
Hard rules: read-only; no shell/build/model/GPU/SSD/powermetrics runs; no file edits or commits;
no new/external hardware; no memory increase; no KV quantisation; no quality loss; no Python in engine.
Each agent attempted its idea's stated cheap kill test offline; anything needing a live run is marked
NEEDS-LIVE with the settling command. Reports are near-verbatim. Nothing here is verified by the coordinator
or built into any engine. A ranked curation is in `SIXTY_SHORTLIST.md`.

Verdict legend: KILL / SURVIVES-NEEDS-LIVE / WAIVER-REQUIRED.

---

## D01 — Lossless BF16 exponent coding — KILL
TAG: EXACT. The engine does NOT keep the dominant HC tensors (1.26 GB of the 1.45 GB target) as BF16 — it
requantises them to Q8_0 at load (`splash-exact/runtime/model/GgufImage.cpp:434-446`, `:123-134`;
`GgufPreparation.cpp:61,226-245,336`). Q8_0 is already 1.06 B/value vs lossless exponent coding ~1.34 B/value,
so applying it would cost bytes, not free them, and "bit-identical" is already violated. Only router+indexer
(~0.19 GB) survive as BF16; ple_key is quantized (`GgufImage.cpp:525`). Offline entropy (measured on source BF16)
of −0.29 to −0.50 GB is from `wt-freebuff/fb-r21/tried-ledger.md:90` — duplicate of spec-61 Idea 5.
KILL TEST: offline — gate 1 (engine keeps BF16) FAILS; achievable in-memory saving ≤~0.06 GB, far below 0.45 GB.
PAYOFF/COST: DERIVED, negative; memory metric. Duplicate of a measured, never-integrated idea.

## D02 — Drafter shares target embedding/LM head — KILL
TAG: EXACT. Premise FALSE — the draft tensor manifest has NO embedding/LM-head tensor
(`TestCheckpoint.hpp:105-111`; `DFlashDraft.hpp:213-227`); draft logits flow through the TARGET's head
(`Runtime.cpp:2112-2113`, `QwenTarget.cpp:103-104`, `DFlashDraft.cpp:332-340`). The ~0.25 GB vocab-sized draft
storage is selector codebooks of different shape, whose int8 compression is already done (spec 34 C2, ~125 MB).
KILL TEST: offline shape/byte comparison — no redundant copy exists, 0 bytes reclaimable.
PAYOFF/COST: DERIVED, zero. KILL on false premise.

## D03 — Lower-bit drafter — KILL
TAG: EXACT. Premise fails: drafter projections are already AF4G64 4-bit (`DraftCheckpoint.cpp:28-42,69-78,86,89`;
`QuantFormat.h:106`). Only norms/codebooks are BF16. The real precision A/B (spec 43) at 8-bit left τ flat
(2.276→2.349), hit +0.004, tg/s +2% (<gate), footprint UP 0.17 GB (`43-.../evidence-mt.log:5,10`) — the freed
bytes were not reinvested as arena slots, so the mechanism did not occur. 3-bit adds τ risk for no new bytes.
KILL TEST: offline — "4-bit drafter" is a no-op; ≤0.2 GB freeable worth <+2% tg/s below noise; duplicate of
measured spec-43 kill.
PAYOFF/COST: DERIVED from measured A/B, negative. KILL.

## D04 — Shrink reserve + lane state to high-water mark — SURVIVES-NEEDS-LIVE
TAG: EXACT. The 0.537 GB runtime reserve (`Model.hpp:639` = 512 MiB) and 0.276 GB lane state
(`RuntimeResources.mm:753`) are FIXED plans, not measured peaks; slack goes straight to the arena
(`RuntimeResources.mm:749`). The engine records only ONE device-wide high-water (`MetalBackend.mm:286`),
not per-category. Only offline trace is a 1-request run with device-wide peaks. Adjacent prior negative
(LOG.md:203) targeted decode staging, not these two buffers.
KILL TEST: NEEDS-LIVE — add env-gated per-allocation high-water counters, drive a 3-turn chat, KILL if slack
= (536870912+276496384) − measured < 150 MB. Settling: instrument + `curl /status` after 3 turns.
PAYOFF/COST: GUESS — ceiling ~1.8% at 150 MB; likely below kill bar. Memory/tg/s. EXACT.

## D05 — Use only the lanes that are used — SURVIVES-NEEDS-LIVE
TAG: EXACT. 4 lanes are a compile-time constant (`ExecutionGeometry.h:16` `SPLASH_MAXIMUM_BATCH_WIDTH 4u`).
All existing `/status` traces show `active_lanes` = 0 (idle) or 1 (one request), never 2+
(`Status.cpp:433`; spec-24 status JSONs). 3 of 4 lanes permanently unused → ~0.5–0.8 GB reclaimable. But
idle lanes are wanted for sibling/branch verification (LOG.md:327, EXTREME_LOG.md:68,74).
KILL TEST: offline lane count CONFIRMS premise (kill test fails to kill). Live A/B needed: rebuild with
`SPLASH_MAXIMUM_BATCH_WIDTH 2u`, compare slots/tg/s vs 4-lane baseline.
PAYOFF/COST: DERIVED/GUESS ~+5% tok/s bound; forcloses sibling-lane ideas; revalidate kCycleRows=32.

## D06 — Right-size prefill scratch, lend the gap — SURVIVES-NEEDS-LIVE
TAG: EXACT. Both halves attested offline: right-size is VERIFIED −516.95 MiB (SHORTLIST.md:163-170; sabotage
passed); 10.7 GB baseline `shared_prefill_bytes`=788807680, resting footprint 10.563 GB
(69/t9/tenGB/BASE_1/result.json:425, footprint-idle.txt:41-42). Lend is I1/D23's mechanism, currently disabled
to hold footprint (spec 49 impl notes:145-147).
KILL TEST: PASS offline arithmetic — resting = 10.563 − 0.542 + 0.247 = 10.27 GB ≤ 10.70 GB (~0.43 GB headroom),
even 10.52 GB with 256 MB lend margin. NEEDS-LIVE: untested decode-lend footprint delta; settling command =
run69.py `--expert-memory 4950M --scen tg4 --env SPLASH_EXPERT_DECODE_BYTES=253000000` + ABAB ≥3.
PAYOFF/COST: memory VERIFIED −517 MiB; lend ≈+2.8% tg/s ceiling (unproven). No quality risk.

## D07 — Arena/page-cache exclusive victim cache — SURVIVES-NEEDS-LIVE
TAG: EXACT. The F_NOCACHE half is ALREADY the production default (`WeightSource.cpp:118-127,153-166`;
SHORTLIST.md:130); only F_RDADVISE-on-eviction is novel. The 1.9 GB overlap figure is unmeasured. Prior
victim-cache replay (splash-iq3-sustained-42-47tps impl notes:128-134) was an in-arena metadata L2, not OS pages;
plain OS page cache measured only 7.25% hits and 7–7.5% SLOWER than F_NOCACHE.
KILL TEST: NEEDS-LIVE mincore() census of arena∩page-cache overlap on a live run; KILL if < 300 MB.
PAYOFF/COST: GUESS, ceiling ~+0.6 tok/s but contradicted by page-cache data; risk of system pressure (spec 69
swap). tg/s via memory.

### D07 LIVE RESULT (spec 72 T10, 2026-11-21) — **KILL**
```
TASK: T10 / D07
GUARD: PASS on both server starts (rc=0): 2362 slots, 4738 MiB arena. --expert-memory 4950M
       hard-coded; no 9200M anywhere. assert_config.sh output captured in guardian files.
CENSUS METHOD: experts.bin ONLY (51,153,717,248 B = 47.6 GiB, 3,122,176 x 16 KiB pages) at
       ~/.kaplumba/models/splash-iq3-packed/experts.bin. Fresh read-only mmap (PROT_READ|MAP_SHARED)
       + mincore() of the whole file; NOTHING read through the mapping. The expert GGUF shards
       were not separately mincored; only experts.bin (the file the arena actually reads from in
       this packed-expert config) was. POSITIVE CONTROL: a 64 MB
       ctrl.bin written+read via a plain fd reports 4096/4096 pages resident under the identical
       mincore routine (both an F_NOCACHE census fd and a plain fd) -> mincore sees cached pages,
       so 0 on experts.bin is real, not a method artifact. Arena set cross-referenced two ways:
       SPLASH_EXPERT_SLOT_TRACE (run 1, 464 MB, 478k read_start) and /status streamed_experts
       (resident 2346 run 1 / 2248 confirm, slots 2362, arena_bytes 4,968,955,904); packed byte
       ranges from experts.idx li=(3*block+s)*512+expert (s=0..2), page-aligned.
OVERLAP RESULT: resident file bytes of experts.bin P = 0 bytes (0.0 MB) at EVERY sample:
       baseline before load, after a 4-turn chat (101/160/160/122 new tokens, greedy), and 7
       mid-chat samples in a confirmation run (2 short turns, sampling every 2 s). Intersection
       O = 0 MB: none of the 2346/2248 arena-resident experts' packed projections have a single
       resident file page. Sanity: system-wide "File-backed pages" was 2.9-3.17 GB during the
       live run (the cache is NOT globally empty - the GGUF shards/binary hold those pages);
       experts.bin specifically contributes zero. O is independent of the exact arena set
       because P=0 is an upper bound on O.
GATE: 0 MB < 300 MB -> KILL. The unmeasured "1.9 GB overlap" claim is refuted by 0 bytes.
MEMORY: swap 1401.5 -> 5222.75 MB in run 1 (+3.82 GB, almost all on the first cold load;
       the 464 MB slot trace added disk/page-cache churn). Confirmation run (no trace, 2 turns):
       swap 5102.75 -> 5192.62 MB, samples flat 5200-5225 MB (+0.09 GB). Compressor peak
       4112 MB (< 8 GB halt). No "KILLED (memory pressure critical)" or pressure-failed event.
       After: no orphan serve-native, queue empty, no config/binary changed.
VERDICT: KILL. With F_NOCACHE the production default (WeightSource.cpp:84-127), the arena's
       ~4.63 GiB of resident experts has NO duplicate in the OS file cache - overlap is
       measured 0, not 1.9 GB. There is no exclusive-victim redundancy to reclaim and no
       evidence F_RDADVISE-on-eviction would help; the prior 7.25% page-cache hit rate and
       7-7.5% slowdown already argue against it. This does NOT revive page-cache expansion
       (still declined); at most it would permit an F_RDADVISE-on-eviction experiment, which
       now lacks a mechanism. No engine change, no new file-cache behavior.
CHANGES: none in engine/installed config. Read-only census + harness in
       ~/.kaplumba/dev/wt-72-d07/ (d07_census.py, d07_confirm.py, mincore_control.py, logs);
       this report appended here and to spec 72 implementation_notes.md. Nothing committed.
CAVEAT (honesty): run 1's slot trace ended without its footer (SIGTERM shutdown) and the
       slot-by-slot reconstruction found 394 vs /status 2346 residents - the exact per-expert
       set is incomplete. It does not affect the verdict: P=0 makes the intersection 0 for
       ANY resident set, and /status independently confirms a full arena.
```

## D08 — Admit only experts to the page cache — KILL
TAG: EXACT. Already the status quo: the ONLY cacheable=true descriptor is ExpertStore's expert reads
(`wt-59-t4i/.../ExpertStore.cpp:1874,1906-1911`; `WeightSource.cpp:153-166`). All four named non-expert fillers
(PLE table, token_embd, GGUF dense, KV spill) use F_NOCACHE (`WeightSource.cpp:45-47`, `SparseRowStore.cpp:44`,
`SlotFile.cpp:534`) and cannot enter the buffer cache. Engine-admitted page-cache bytes are ~100% experts by
construction → meets "experts ≥90%" kill condition. Measured Cached Files 4.29 GB tracks expert arena 5.463 GB.
KILL TEST: offline code audit. PAYOFF/COST: DERIVED ~0; risk of disabling the validated +1.7 tok/s page-cache win. KILL.

## D09 — Byte-weighted eviction across quant layouts — KILL
TAG: EXACT. "Per-byte" only means cross-pool slot rebalancing (arena is one homogeneous pool per layout;
all slots byte-identical within a pool: `ExpertStore.cpp:210-226,88-94`; eviction is LRU-ARC per slot,
`SlotRecycler.cpp:105-109,167-175`). Real sizes 1.51–2.66 MB, not 1.9–2.3 MB. The exact kill-test replay
already exists: spec 48 `knap.rb` "marginal hits per byte" ABAB×3 gave +0.1 hit-pt/+1.6% tg/s (inside spread);
spec 28 per-layer replay +1.07 hit-pt/+2.2% (FAIL vs +5%). Duplicate of LOG.md:132-135.
KILL TEST: prior replays ≤+1.07 hit-pt ≪ +3 required. PAYOFF/COST: DERIVED ~+0.2 tok/s, not worthwhile.

## D10 — Cache per projection (down only) — KILL
TAG: EXACT. down consumes the gate/up intermediate, so a down-only-cached expert still reads gate+up on every
use (`MoE.cpp:100-102,168-170`). Residency is binary per WHOLE expert (no per-projection field:
`ExpertStore.cpp:232,387-398`; `moe_expert_slab.h:90`). Offline byte bound: down-only reads ≥57% of expert bytes
vs 25% (whole LRU) or 12% (whole Belady) at same bytes → 2.3–4.6× MORE reads → LOWER tg/s. Also duplicates
killed hot-pinning and piece-split ideas; "shorter wait" refuted (demand-pieces-ab.md:40-45).
KILL TEST: decisive offline byte arithmetic. PAYOFF/COST: DERIVED, strongly negative.

## D11 — Resident one-pass proofreader — SURVIVES-NEEDS-LIVE
TAG: EXACT. Self-identifies as spec-70 self-drafter. Flagship `splash-self-draft-resident/spec.md` phase-1 gate
never run (empty impl notes; no probe flag in engine). τ half recorded PASS offline (SHORTLIST.md:175: τ
2.84→5.53, 1.94× ≥1.3× gate; q_res MODELLED, sabotage 1.31×). Prior phase-2 KILL (README.md:9) was accuracy-based
on non-exact drafting; exact q′ acceptance makes D11 distinct.
KILL TEST: τ disjunct settled offline in favor; 25 ms disjunct NEEDS-LIVE — implement resident-only 8-row probe,
time ≥300 tokens; KILL if >25 ms. Settling: gpujob.py with `SPLASH_SELF_DRAFT_PROBE=1`.
PAYOFF/COST: DERIVED τ / GUESS step-time. 1.94× is a token ratio, not tok/s; step cost never counted.

### D11 LIVE RESULT (spec 72 T11, 2026-11-21) — **KILL**
```
TASK: T11 / D11
GUARD: PASS on both server starts (rc=0): 2362 slots / 4738 MiB, --expert-memory 4950M hard-coded;
       no 9200M. Guard output in wt-72-d11/out/{fwd,base}/BASE_1/guard.txt.
PROBE: SPLASH_SELF_DRAFT_PROBE=1 (default off) added to runtime/model/Runtime.cpp finalizeDecode:
       per-cycle [d11probe] gpu_ms/wall_ms/verify_rows/accepted/retained to server.log. READ-ONLY logging —
       does NOT touch KV/logits/verify acceptance (per task "proposal probe only"). Exactness mechanism for a
       real resident draft = the existing decode_accept_dflash kernel's min(1,p/q) over proposalProbabilities;
       feeding the resident-only dist as q keeps output distribution-exact. THIS WIRING IS NOT PRESENT — the
       engine accepts only DFlash's q; the q'-acceptance logic the task asked to verify is ABSENT.
FORWARD TIME: pure GPU compute (gpu_command_span_ns - host_spin_gpu_ns; a resident-only pass issues NO SSD
       reads so host_spin~0 and wall ~= pure compute):
         - 8-row DFlash cycle (BASE, draft+8-row verify+accept), 625 cycles: p50 6.24 ms / p95 8.18 ms.
         - 1-row target forward (FWD, target-only-greedy), 1534 cycles: p50 5.80 ms / p95 6.59 ms.
       Resident-only 8-row forward <= full cycle's ~6-9 ms << 25 ms gate -> FORWARD GATE PASSES (not the killer).
       (Raw gpu_span p50 228 ms is 221 ms of GPU-idle SSD-read spin, NOT compute.)
τ MEASURED: baseline DFlash τ = 2.459 tokens/cycle (625 cycles, greedy), per-position acceptance
       a_k = [0.662, 0.536, 0.590, 0.557, 0.575, 0.476, 0.500] (k=1..7), τ from alphas = 2.459 (matches).
       Need >= 2.459*1.3 = 3.20 for the 1.3x gate. PROBE τ NOT MEASURED: the resident-only forward-to-logits
       that produces q_res was NOT built — it needs a new 48-layer GDN/KV-isolated graph; the prior dedicated
       agent (agent/selfdraft 2de97fa) explicitly declined it as poor value. Available τ evidence is all
       modelled/adverse: SHORTLIST 2.84->5.53=1.94x was q_res MODELLED as (1-eps)p+eps*DFlash with
       eps=0.79*(1-coverage); random resident set collapses 1.94x->1.31x (AT the gate); prior phase-2
       KILL (README.md:9) had 0/180 tokens fully resident, 12-21% routes missing/block, ~13% MoE error/block;
       break-even calibration error kappa~1.8x. Real q_res distortion is NOT a controlled DFlash blend, so
       the >=1.3x gain is NOT DEMONSTRATED -> tau GATE FAILS.
EXACTNESS: flag is log-only, so this run's output is structurally identical to dfcca31 (no numerics path touched).
       But a SHIPPED resident draft would need the q'-acceptance wiring, which is absent; exactness of an
       integrated version is therefore also NOT demonstrated (and task forbids changing the accept path here).
MEMORY: swap 2619 -> 5249 MB (FWD 5149->5109, BASE 5265->5249; peak ~5265), +2.6 GB over baseline, below the
       10 GB CRITICAL halt. Compressor peak ~5.0 GB (<8 GB). fp_peak 11.45 GB FWD / 11.6 GB BASE, steady
       10.68/10.69 GB. No "KILLED (memory pressure critical)", no orphan serve-native, queue empty, no
       config/binary installed-path change.
VERDICT: KILL. Forward-time gate PASSES (~6-9 ms pure compute, well under 25 ms) — that is NOT the reason.
       KILL because (1) the >=1.3x τ gain is not measured and the only real/prior evidence is adverse
       (1.31x random-set collapse, 0/180 fully resident, prior non-exact KILL), and (2) the q'-acceptance
       exactness wiring is absent. Modelled 1.94x is a token ratio with a big calibration uncertainty and
       never counted the resident pass cost.
VARIANT IF PROMISING: extend addVerifyLookahead's resident-only MoE to a full 48-layer forward-to-logits with
       isolated GDN/KV, log per-position q_res, feed q_res as proposalProbabilities into decode_accept_dflash
       (exact q'), and re-measure τ on >=300 held-out tokens with the chat sampler. Low priority given the
       proxy evidence; do NOT wire default-on.
CHANGES: wt-72-d11 (off dfcca31, own build dir): runtime/model/Runtime.cpp (probe logging ~14 lines),
        bench/{run69.py,drive_d11.sh,analyze_d11.py}, out/{fwd,base} traces + guard. Uncommitted.
```

## D12 — Layer-skip self-draft in GPU idle time — SURVIVES-NEEDS-LIVE
TAG: EXACT. GPU kernels are only 33.2% of a 123.41 ms cycle (29-cycle-reconcile/evidence/reconcile.md:15-23),
so ~66% non-GPU — but genuinely spare headroom is only ~3–6 ms/cycle (LOG.md:248); "75% idle is free draft
time" is optimistic. No offline data for 50%-layer draft acceptance; only modelled full-forward self-draft τ.
Prior self-draft phase-2 KILLED (README.md:9). Not a strict duplicate.
KILL TEST: part 1 DERIVED (idle window ~66 ms SSD wait, spare 3–6 ms); part 2 NEEDS-LIVE — build
`SPLASH_SELF_DRAFT_SKIP_LAYERS=24` probe, compute τ; KILL if gain <1.3× or draft doesn't fit idle window.
PAYOFF/COST: GUESS, high-risk; tg/s.

## D13 — Abort rows mid-forward by actual miss cost — KILL
TAG: EXACT. Its stated kill test (byte-vs-τ) is the already-rejected cost-min-W tradeoff: 1.55% ms/token gain
< 3% bar (SHORTLIST.md:45-51). T7 τ survival values (k8: increments 0.508/0.318/0.204/0.151/0.102/0.072);
rows 5–7 already unverified in ~94% of cycles (mean 2.32 rows, SHORTLIST.md:57-60) so their reads are already
skipped (`ExpertStore.cpp:599`). No mid-forward information gain (acceptance known only at LM head).
KILL TEST: offline τ-vs-cost reduces to cost-min-W (<3%). PAYOFF/COST: DERIVED ceiling ~−1.5 to −2.8%, KILL.

## D14 — Overlap-biased proposal q̃ — KILL
TAG: EXACT. Verbatim duplicate of spec 44 "residency-biased drafter", already KILLED offline with a hard upper
bound: ≤8.8% of draft misses addressable (3 layers), ≤6.5% of bytes, realistically ~2% < +3% keep bar
(`44-.../implementation_notes.md:7-13, tasks.md:8`; 60-decode-speed-freebuff/ideas.md:153). Exactness premise
TRUE but irrelevant. The "87%" is spec 32 V2's opportunity figure, explicitly NO-GO offline.
KILL TEST: duplicate kill. PAYOFF/COST: DERIVED ≤~2%, tg/s. KILL.

## D15 — Sibling branches under a byte budget — KILL
TAG: EXACT. Measured union-of-experts from a 470-cycle×48-block route trace: 21.8→45.5 distinct experts (2.09×)
going 2→8 rows, ~6 NEW experts per added row, cross-row overlap ~2/10 (`26-haiku-idea-sweep/out/h1-traces.md:11,13-14,55`;
`27-sim-row-ideas/impl notes:14`). Plan.md:63/impl notes:41-42 say R7 needs bytes(W) nearly flat — contradicted.
τ saturated at ~1.10×. Adjacent to killed free-rider family.
KILL TEST: offline union arithmetic — byte budget blown in 1–2 layers → pruned before any τ contribution.
PAYOFF/COST: DERIVED KILL; bytes ~+0.5–0.6 GB/cycle at W=8. tg/s negative.

## D16 — N-gram rows only where DFlash agrees — KILL
TAG: EXACT. Duplicate of killed prompt-lookup-codrafter (spec 02/23): +0.03% to −6% τ
(README.md:6; 23-report.md:37). No code/summary dump exists in any offline data (23-report.md:17,40). Gate is
self-defeating: "match DFlash top-2" restricts rows to candidates Phase 2 already verifies (t8-row-cost.md:22-23)
→ zero new acceptance, +1 row (~22 ms + near-linear bytes). DFlash top-2 already covers 72–82% of recoverable
rejections. KILL TEST: offline structural + data-absence kill. PAYOFF/COST: DERIVED ~0/negative. KILL.

## D17 — Draft next block during last layers' disk waits — KILL
TAG: EXACT. P(all accepted) from T7 data (k8,W8): MEASURED top-1 111/3154 = 3.52%; k=8 generous = 7.17%
(DERIVED); even relaxed W=4 k1 = 23.9%, W=5 k8 = 20.4% — all < 25% kill threshold. Only W≤3 (1–2 draft tokens)
clears 25%, far below the 8-layer/7-token block assumed.
KILL TEST: fully offline acceptance arithmetic → KILL. PAYOFF/COST: DERIVED; speculative block discarded 93–96%
of cycles; wasted work. tg/s.

## D18 — Check reader-thread cores — KILL
TAG: EXACT. Reader threads self-assign a P-core QoS as first action of `readerLoop()` —
`SsdReaders.cpp:233-235 QOS_CLASS_USER_INITIATED`, wt-stack:521-523 `QOS_CLASS_USER_INTERACTIVE` — so the
"nice 5 → E-cores" premise is false. The fix already exists (commit 48c38bc) and a prior spec's QoS check found
"not a lever" (splash-new-approach-r1/tasks.md:2). EXTREME_LOG.md:70 claim is conditional on E-core residency
that does not hold. KILL TEST: offline source check. PAYOFF/COST: GUESS ~zero; tg/s. KILL.

## D19 — Re-measure the SSD ceiling now — SURVIVES-NEEDS-LIVE
TAG: EXACT. Gate: Bucket C exists only if ceiling ≥6.875 GB/s. Prior receipts conflict: 5.56 GB/s @8 threads /
6.94 @16 (49 impl notes:60-61), 4.8 @expert-size (ssdsweep-20261115.txt:83), 4.3–7.71 elsewhere. Depends on
current free space/layout/QoS, not derivable offline. Harness exists (49/bench/ssdbench.py).
KILL TEST: NEEDS-LIVE — `df -h` + ssdbench.py 8/16 + C sweeper; KILL (Bucket C dead) if rand2m median <6.875.
Even 6.94 ceiling → ~15.3 tok/s < 16 target. PAYOFF/COST: DERIVED, informational; one ~40 s offline bench.

## D20 — Bundle shortlisted VERIFIED small items — SURVIVES-NEEDS-LIVE
TAG: EXACT. Premise partly false: only 2 of 3 items are VERIFIED (gen-stamp prepare, R-row sampling); GDN
phase-B row bound is a GUESS in LOG.md:189-190 with exactness caveat (finite placeholders). All CPU-only,
speed unmeasured (SHORTLIST.md:3-5). "+2–5%" unmeasured; offline ~0.17%/cycle for gen-stamp. No prior kill.
KILL TEST: offline premise check falsifies "all verified"; NEEDS-LIVE GPu A/B for actual speed. Settling:
gpujob.py with baseline vs flag-gated bundle + ident.py. PAYOFF/COST: GUESS ~1% not 2–5%; cheap; relabel item 3.

## D21 — Expert L2 in reclaimable page cache — KILL
TAG: WAIVER:Cached Files. This IS the already-shipped +1.7 tok/s page-cache flag change
(`SPLASH_EXPERT_READ_CACHE=1`+`SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded`, F_NOCACHE→F_RDAHEAD), MEASURED
(+1.72 tok/s, identical footprint, spec 69:113-116) and ALREADY WIRED into splash-chat launcher lines 33-35
(spec 69:283-293,382-394). Marginal payoff = 0. The "51%→75%/+4 GB" is a conflation with the arena-capacity curve
(D26), not page cache; real page cache grew ~0.2–0.5 GB, gets 7.25% hits at 4.3 GB, 7–7.5% SLOWER than F_NOCACHE.
KILL TEST: offline duplicate/bank check. PAYOFF/COST: MEASURED +1.72 but already banked; now 0. KILL.

## D22 — Memory-pressure-elastic arena — WAIVER-REQUIRED
TAG: WAIVER:memory. Mechanism ALREADY EXISTS (`main.mm:53-56` pressure source, `MemoryGovernor.cpp:274-275,198-201,324-332`);
D22 only lifts the cap past 10.7 GB — the waived rule. "15 tok/s" is real only for a fixed ~15 GB config the user
explicitly reverted and forbade (impl notes:378-385); swap grew +86–134 MB, not 0-swap gate. Not a logged duplicate.
KILL TEST: offline — mechanism duplicate + payoff needs forbidden cap raise. NEEDS-LIVE for dynamic-sustain question
(gpujob ABAB with swap/pressure monitoring). PAYOFF/COST: DERIVED +~2.3 tok/s at +~4 GB (forbidden). WAIVER.

## D23 — Measure I1 (lend +0.8 GB scratch during decode) — SURVIVES-NEEDS-LIVE
TAG: WAIVER:memory (approved for measuring only; NOT default-on; 10.7→11.5 GB). Mechanism verified present
(`ExpertDecodeBudget.hpp:58-62`, `Runtime.cpp:690/699/708`, `:3987-4013`); budget 5750M = 4950M + ~800M
(wt-70-t18/out/notes.md:20-26). Cache curve predicts +1.2 tok/s (+8–12%), but spec 69 found a fixed-slot-table
limiter. No data collected — the one attempt died from memory-pressure incident (STOP.txt).
KILL TEST: NEEDS-LIVE — ABAB ≥3 pairs (run69.py 4950M vs 4950M+`SPLASH_EXPERT_DECODE_BYTES=5750M`),
report footprint/peak/wired/swap. PAYOFF/COST: GUESS/DERIVED; memory waiver; default-on needs new user decision.

### D23 LIVE RESULT (spec 72 T04, 2026-11-20) — **KILL**
MEASURED via `gpujob.py d23` + `wt-72-d23/bench/run69.py --expert-memory 4950M --scen tg4`, installed binary
`~/.kaplumba/bin/stack/splash` (confirmed contains both flags; no build/engine change). Guard PASS on all 11 server
starts (2362 slots / 4738 MiB). Arms A=no override, B=`SPLASH_EXPERT_DECODE_BYTES=5750M` +
`SPLASH_EXPERT_GROW_LOG=1`; one fresh server per arm-rep.
- **tok/s (per-run tg4 medians):** A `[11.37, 10.93, 11.29]` → median **11.29**, spread 0.44; B `[10.95, 11.84, 11.68]`
  → median **11.68**, spread 0.89. Gain **+0.39 tok/s (+3.5%) is INSIDE spread**; paired deltas `-0.42 / +0.91 / +0.39`
  include a negative pair → no result (spec 72 rule: gain inside spread is not a result).
- **Memory:** steady `phys_footprint` A 10.70 GB → B **11.54 GB** (+0.84 GB, the approved resting waiver); **peak
  11.45–11.61 → 13.15–13.40 GB (+~1.8 GB, larger than the approved +0.8 GB)**. Wired peak 15.66 GB (B) vs 14.19 GB
  (A); Cached Files 2.5–5.0 GB both. Swap 1674→1650 MB (net **−24 MB**, zero growth; tiny +8/+16 MB within-run blips
  only). No pressure/KILLED events; compressor peak 4.84 GB < 8 GB halt.
- **Mechanism (grow log):** each B run shows 3–4 `resident grow kept … capacity=6029312000` (5750M) events followed
  by `resident shrink kept … dropped=397 capacity=5190451200` (back to 4950M) — **the grown arena is reverted every
  turn**, with 3–17 `admission refused … host memory reserve protected` retries. The cache does NOT stay grown, so the
  predicted resident-slot benefit never sustains; the +0.84 GB steady / +1.8 GB peak is paid for little gain.
- **Exactness:** fixed single prompt (tg1) greedy answer md5 `03c7bde08c2da4bfbcd599e54ab254c4` **identical** across
  A, B, and both diagnostic controls. Multi-turn tg2–tg4 diverged in B, but the same divergence reproduced with the
  grow-log flag alone on baseline, so it is general timing sensitivity of the speculative greedy path, not attributable
  to the decode-budget override. No clean quality-regression claim; fixed-prompt identity holds.
- **Verdict KILL:** speed gain inside spread + a negative pair; mechanism thrashes (grow→shrink each turn); peak
  footprint +1.8 GB beyond the approved waiver. **Stays flag-gated; NOT wired into splash-chat; default-on needs a new
  user decision.** Evidence: `~/.kaplumba/dev/wt-72-d23/out/{abab,ident,identAA,identLOG}/`.

## D24 — Bytes-aware drafter fine-tune — KILL
TAG: WAIVER:drafter retrain. Forbidden by spec 70 (spec.md:21,27) and duplicate of killed drafter fine-tune
(splash-draft-finetune/impl notes:111-118: τ −0.26%, NO-GO; "Don't repeat it" spec 68:20; README.md:28 dead×4).
"Bytes saved" collapses to τ (per-cycle bytes fixed by W). q-reweighting levers moved τ ≤0.0038%; learned
re-rank NO-GO. Dataset has no per-token byte labels. KILL TEST: duplicate kill. PAYOFF/COST: DERIVED ~0,
cost = retrain + waiver. KILL.

## D25 — Drafter routing head — KILL
TAG: WAIVER:drafter retrain. Forbidden by spec 70 (spec.md:21,27 "no drafter retraining") and adds new resident
weights (`DFlashDraft.hpp:197-227` has no router head). The signal already exists free & stronger from the target's
own next-block router (`ExpertStore.cpp:1082-1091`). Duplicate of killed "trained drafter predicts experts" family
(h4-literature.md:69-90, README.md:28-29, 79%-at-128 Markov predictor). Perfect-predictor ceiling ≤6.5% of bytes
(realistically ~2%) < +3% bar (44-residency-biased-drafter:10); D14 consumer is itself an unproven upper bound.
KILL TEST: offline duplicate + ceiling. PAYOFF/COST: DERIVED ≤2%, memory increase forbidden. KILL.

## D26 — Reach 4,464 slots by any mix — KILL
TAG: WAIVER:memory. 4,464 slots IS the ~15 GB config (8940 MiB arena → 15.3/15.6 tok/s at 15.57 GB peak;
69 impl notes:18), not a 10.7 GB config. At 10.7 GB, non-arena footprint is 5.45 GB → need to free ≈4.1 GB;
#1–#10 reclaim ≤~1.9 GB (shortfall ~2.2 GB); page-cache route killed (Metal wires file pages, 69 notes:236-272).
That exact memory raise was wired, measured (14.45–14.84 tok/s at 15.1–15.9 GB), then explicitly REVERTED by the
user with an order not to re-wire (69 notes:378-381). "~20+" stacks an unmeasured τ ratio (τ=2.6 needs W≈6, T(W)
unmeasured, R7 gate "likely NO-GO"). KILL TEST: offline budget+duplicate+arithmetic. PAYOFF/COST: GUESS, requires
forbidden +4 GB. KILL.

## D27 — Persist hot set across restarts — KILL
TAG: WAIVER:Cached Files. Premise object absent — no LRFU, only `{Arc, Lru}` (`ExpertCachePolicy.hpp:9`),
in-memory recycler state cleared on reset (SlotRecycler.cpp:280-290), no serialization found. Warm-page mechanism
falsified: all reads via F_NOCACHE fd, page-aligned to bypass buffer cache (`WeightSource.cpp:43-47`,
`ExpertStore.cpp:37-43,455-472`), no F_RDADVISE/posix_fadvise anywhere. Duplicate of rejected "demand reads bypass
page cache" (SHORTLIST.md:128-136: warmed-resident-at-demand delta = 0). KILL TEST: offline code+prior replay.
PAYOFF/COST: DERIVED TTFT gain ~0; positive cost. KILL.

## D28 — Cost model to rank A vs B — KILL
TAG: EXACT. Meta/analysis tool — edits no code. The cost model ALREADY EXISTS: T(W)=62.35+21.95·W ms
(68/t3-report.md:50-56), used as spec 70's R7 GO gate. Its only offline ranking application already failed the 3%
bar (SHORTLIST.md:45-51 cost-min-W 1.55%). T2 sweep varies only slots (τ/rows fixed) → 3-variable fit unidentifiable;
per-step tok/s/τ fields are corrupted (negative values, 67 grep matches). Most of D01–D17 act outside the model's
(slots,τ,rows) variables, so "rank them" is unsupported; no effort dataset exists. No "Kill:" line was even defined.
KILL TEST: offline — unidentifiable/duplicate/no speedup. PAYOFF/COST: GUESS none direct. KILL.

## D29 — Spend reclaimed bytes on miss-heavy layers — KILL
TAG: EXACT. ALREADY IMPLEMENTED: engine ships a static non-uniform greedy 48-layer slot table
(fable-bundle-4/.../ExpertStore.cpp:393-400, 58–143 slots). The sim D29 mandates (sim_pools.py perblock_lru)
shows per-block 48.2% < shared 53.0% at 2,362 slots; hard caps lose 4.8pp (LOG.md:141); winning config removed
the table (impl notes:383-394). No miss-per-layer skew (traffic uniform ~43 pairs/layer/cycle).
KILL TEST: offline — duplicate + sim against. PAYOFF/COST: DERIVED ≤0/negative, tg/s. KILL.

## D30 — PLE gather fully off critical path — SURVIVES-NEEDS-LIVE
TAG: EXACT. Both kill conditions FAIL to kill: (1) spec 25 was research-only, implemented no fix
(25/spec.md:5-6; impl notes:6); PLE rows still stage via a `graph.host` node at verify time that holds all later
GPU work (Qwen4Steps.cpp:368-375; MetalBackend.hpp:201-203), and the only prefetch() is prefill-only (:264-290).
(2) PLE wait MEASURED >1 ms: `stage_ms.p50=2.048` (54/t5_sweep result.json:44-55) and 8.192 ms
(24-memory-audit status-idle-loaded.json:210-223); arithmetic ~1.8 ms/cycle. KILL TEST: offline no kill; NEEDS-LIVE
A/B of proposed draft-time prefetch. PAYOFF/COST: DERIVED ~2 ms/cycle ~3% of a 64 ms cycle; tg/s; moderate work,
no memory increase, exactness preserved with invalidation gate.

---

# PREFILL

## P01 — Layer 47 keeps only K/V for non-final rows — SURVIVES-NEEDS-LIVE
TAG: EXACT. Extends spec 52 T4 (`SPLASH_PREFILL_LIVE_LAST`) which already skips only layer-47 routed-MoE work
(`ffn.liveRows`, Qwen4ExpTarget.cpp:247-252); dense Q/gate, attention, o_proj, FFN HC mix, shared expert still run
— so P01 is genuinely new, not a duplicate. Layer 47 is 1/48 → 2.08% hard FLOP ceiling; P01's incremental saving
~0.6–1% (MoE already excluded; K/V + indexer-key retained). Bitwise-exact plausible (non-final rows' post-mixer
state read by nothing; K/V written from pre-attention `b.normalized`) but unproven.
KILL TEST: FLOP part DERIVED (does not kill); bitwise-logits NEEDS-LIVE — build KV-only flag + run spec-52 ident
harness (chain_ident_t2.sh pattern), require identical md5 + sabotage changes chat4. PAYOFF/COST: DERIVED ~0.1–0.2 s
off ~13 s paste5k; memory neutral; GUESS until live A/B.

## P02 — Skip QSA indexer queries below 2048 — KILL
TAG: EXACT. ALREADY IMPLEMENTED three ways: host sparse-gates (`Qwen4ExpTarget.cpp:238,292,312`), score-kernel
early return (`block_indexer.metal:238`), select-kernel dense path (`:352`). Budget is 512×4=2048
(`Qwen4Exp.hpp:87-88`, `QwenHybridLayout.hpp:176`). Keys/projections retained. Residual: query projection dispatched
for dense rows but product consumed only by skipped score kernel — narrow leftover, needs own idea.
KILL TEST: offline grep — no change left. PAYOFF/COST: DERIVED 0 new gain, TTFT/pp/s. KILL.

## P03 — Persistent system-prompt/template KV + GDN snapshot — KILL
TAG: EXACT. Kill test asks for system-prompt token count: splash-chat sends 0 system tokens by default (web
chat.html:281,602,796; CLI splash-chat.new:459-464), plus a 5–7-token chat-template generation prompt
(test_chat_templates.py:586-590). Nothing to skip. Capability already ships (`--persistent-cache`,
DEVELOPMENT.md:542,551-553) and shared long system prompts already reuse via ≥2048-token restore points
(DEVELOPMENT.md:3248-3251,576-577) which a ~7-token template never reaches. KILL TEST: offline count → payoff ~0.
PAYOFF/COST: DERIVED, TTFT ~0, positive cost. KILL.

## P04 — Persistent document cache across sessions — KILL
TAG: EXACT. ALREADY IMPLEMENTED: `--persistent-cache` (DEVELOPMENT.md:542), content-addressed hash chain
(`KvCache.cpp:18-26,90-97`), GDN state checkpoints (`StateCache.hpp:21,134`), restore points ≥2048 tokens
(DEVELOPMENT.md:576). The exact stated kill test (one-token change truncates at block) already exists as a unit
test (`kv_page_cache_test.cpp:129-141`). Logged done (EXTREME_LOG.md:104, PREFILL_LOG.md:121-124: DERIVED >2×
when >50% shared, zero on cold). KILL TEST: offline duplicate. PAYOFF/COST: DERIVED incremental 0; TTFT warm.

## P05 — Save each chat's state every turn — KILL
TAG: EXACT. ALREADY IMPLEMENTED end-to-end: StateCache + WriteBehind persistence (`StateCache.hpp:134-137,269-271`,
`Cache.cpp:147,1860`, `Engine.cpp:1512,184,1143-1145`, `RuntimeResources.mm:1166`). Shipped/tested
(`persistent_cache_test.cpp:399-402`). Saving is opportunistic (≥2048 tokens, 10 s delay — WriteBehind.hpp:23-36),
the tuned behavior. Forcing per-turn saves adds SSD writes for no benefit. KILL TEST: offline duplicate.
PAYOFF/COST: DERIVED ~0 incremental. KILL.

## P06 — Edit/regenerate reuse up to divergence point — SURVIVES-NEEDS-LIVE
TAG: EXACT. Today's checkpoint spacing is 4096 tokens (2× the 2048 draft window), NOT 256
(`Engine.hpp:23-27`, `Model.hpp:593,601`). 256 would break the `>=draftContextTokens` invariant
(`Engine.hpp:28-30`) and is a design change, not a constant. Checkpoints are ~113–118 MiB composite state,
disposable/reclaimable. No prior kill. KILL TEST: "read spacing" → NOT already implemented, survives. NEEDS-LIVE
A/B of edit/regenerate TTFT at 4096 vs 256 + peak footprint check (16× more checkpoints, ~3.7 GB if all resident).
PAYOFF/COST: GUESS, TTFT on edits only; memory capture cost scales ~16×.

## P07 — Drafter context prefill off critical path — KILL
TAG: EXACT. Kill test = draft-prefill GPU ms in paste5k op profile (kill if <0.3 s). All draft-context-prefill
kernels sum to 1.03 ms (t6) / 0.98 ms (t3) — ~290–300× below the 300 ms threshold; not even listed in the per-kernel
census. These kernels build only KV rings/window, no draft logits (DraftAttention.cpp:217-292; PREFILL_LOG.md:217-219).
"Last 2048 rows only" is already implemented (materialization_rows=2048, avoided_rows=2624). ANE already NO-GO.
KILL TEST: offline op profile. PAYOFF/COST: DERIVED ~0 (≤0.01% of paste5k); TTFT. KILL.

## P08 — Fuse MoE combine into down epilogue — KILL
TAG: EXACT. Kill test "per-kernel bytes in existing census": X3 per-kernel census (`64-radical-prefill-tests/
evidence/x3/kernel-time-summary.md:10`) puts the ENTIRE moe_combine at 0.089 s for whole paste5k (MoE glue total
0.225 s = 0.75% of 11.888 s GPU work). Claimed 0.2 s saving exceeds the whole kernel's runtime. Offline byte
arithmetic (52,668 grouped rows×2560×2 B×2 = 26 GB/273 GB/s ≈ 0.095 s) matches census, ~2.2× below claim.
Fixed slot order is already the per-slot summation in moe.metal:423-447. Prior negative LOG.md:237-238.
KILL TEST: offline census. PAYOFF/COST: DERIVED ≤0.089 s (<0.75%). KILL.

## P09 — Start typeahead on first turn at paste — KILL
TAG: EXACT. ALREADY SHIPPED default-ON in deployed `splash-chat` (`SPLASH_CHAT_TYPEAHEAD` default "1", lines
70/223/476; server gate line 70-72; engine keep-lane `Engine.cpp:2658-2663,2728-2733`). Client created every loop
iteration (turn 1 included); paste arms 300 ms pause → `client.trigger` (lines 270-277,339-355). Win already
MEASURED: Enter TTFT 5.806 s → 0.706 s (8.2×, PREFILL_LOG.md:11); spec-59 T3c shipped it.
KILL TEST: offline — trigger already fires on turn 1 and paste. PAYOFF/COST: MEASURED but incremental 0. KILL.

## P10 — Prefill long paste while arriving/edited — SURVIVES-NEEDS-LIVE
TAG: EXACT. Not a killed duplicate (SHORTLIST.md:148-155 kills only the ZERO-remainder variant; P10 keeps a nonzero
remainder). Premise holds: engine already chunks at 2048 rows (DEVELOPMENT.md:395,3241-3242), split-invariance proven
bitwise for all cuts ≥33 rows with SPLASH_SPLIT_INVARIANT=1 (T4i; 2048-aligned cuts qualify), and the shipped typeahead
client already prefills on paste + re-prefills on edit with kept-lane rollback (59/t3c/splash-chat.new:126-127,262-347).
P10 is a refinement (2048-aligned cut vs word-boundary). KILL TEST: offline no kill; NEEDS-LIVE — ABAB ≥5 of ~5k paste
with pause before Enter, typeahead on/off, compare answer md5 + post-Enter TTFT. PAYOFF/COST: DERIVED 8.2× at d=382,
~4–5 s off Enter; flag tax +86–156 ms; must confirm peak RSS + bitwise equality live.

## P11 — Pre-read experts at paste time — KILL
TAG: EXACT. Duplicate of near-killed early-layer-router idea (PREFILL_LOG.md:23-25: "~0 on paste5k"). Long chunks
touch 433/512 experts per layer (PREFILL_LOG.md:18-19), so a layer-0 prior skips nothing. Read-ahead ceiling ≤6%
(PREFILL_LOG.md:6-8), 5–13% bound, "already killed: pre-read planning" (LOG.md:254). Routing is per-layer hidden
state (`MoE.cpp:226`), not embeddings; existing read-ahead already stronger (`ExpertStore.cpp:1082-1091`). No usable
paste trigger (web harness file/image-only). KILL TEST: offline duplicate + ceiling. PAYOFF/COST: DERIVED ≤6%, ~0 on
paste5k; positive cost. KILL.

## P12 — Background-prefill attached file on attach — SURVIVES-NEEDS-LIVE
TAG: EXACT. Not a done/duplicate: attach/paste are client-side only in chat.html:857-872,706-722 (no server call);
only send calls `/v1/chat/completions` (chat.html:782-810,877); no pre-attach prefill endpoint exists (server.py:205-222).
Required primitives DO exist: background score jobs + cache_salt + prefix-cache reuse (`protocol.py:177-180`,
`frontend.py:598-639`, `metrics.py:240 cached_tokens`) and split-invariance at remainder ≥33. Prior typeahead won
4–5 s off Enter (PREFILL_LOG.md:10-13,63-66). KILL TEST: offline feasibility PASS; NEEDS-LIVE — background
prefill-only job at attach + same cache_salt at send; KILL if cached_tokens doesn't rise / Enter TTFT doesn't drop.
PAYOFF/COST: DERIVED ceiling ~4–5 s off TTFT at unchanged memory; depends on attach→Enter gap covering ~12 s prefill.

## P13 — Keep prefix cache through model reload — KILL
TAG: EXACT. Self-declared fold into P04/P05. ALREADY SHIPPED: `--persistent-cache` (DEVELOPMENT.md:542-546),
model-identity keying (`RuntimeResources.mm:522-529,1016-1046`), cross-process adopt test
(`persistent_cache_test.cpp:382-402`). KILL TEST: offline duplicate. PAYOFF/COST: DERIVED incremental 0; TTFT.
KILL (flag is Off by default — ops setting, not new idea).

## P14 — Thermal/clock check — SURVIVES-NEEDS-LIVE (coordinator: KILL recommended)
TAG: EXACT. Not a logged duplicate, but premise already REFUTED by archived live data: 7.11 TFLOPS flat over
68 s/7500 projections (50-prefill-gpu-20pct impl notes:104); ~2% worst drop under concurrent 4.8 GB/s SSD reads
(:110); no CPU+GPU thermal interaction over 40 s (51 impl notes:18; x2-report.md:187); sustained decode beat burst
(decode-bandwidth:127). powermetrics needs interactive sudo (refused via `sudo -n`, spec 58:598). Only observed drift
~5% with speculative thermal attribution. NEEDS-LIVE powermetrics command provided, but agent recommends KILL as
already-refuted. PAYOFF/COST: DERIVED ~0; diagnostic, no concrete mechanism. TTFT.

## P15 — Use every CPU matrix unit — KILL
TAG: EXACT. Kill microbench already recorded: thread sweep 1/2/4/10 → 1.59/3.23/3.31/3.23 TFLOPS — saturates at
2 threads (both P-cluster SME units) (51-impl-notes:19-20; 58-impl-notes:669). E-cluster has no usable SME (0.13–0.16
TFLOPS at background QoS); extra throughput only from NEON fp32 FMA (different technique). Production split already
uses 2 sgemm workers = 2 SME units. Further CPU gain is panel-memory-bound, not matrix-unit-bound (EXTREME_LOG.md:117).
KILL TEST: offline recorded microbench. PAYOFF/COST: DERIVED ~0; TTFT/pp/s. KILL.

## P16 — CPU takes whole layers of dense projections — KILL
TAG: EXACT. Verbatim re-proposal of spec 58 R18c/T19d "look-ahead", BUILT and REJECTED: paste5k md5 wrong AND
non-deterministic (r1 967dfd52, r2/r3 2d924b8e vs ref 47452f30) — "a race or a hazard, not rounding"
(58-agy_manager.md:9; tasks.md:43; spec.md:200, HANDOVER.md:32-33). Replacement R20 is exactly the same-step column
split P16 proposes to replace. Even the optimistic ceiling was ≤0.54 s (58-impl-notes:984,1013); whole-layer CPU
runs ~4× slower than GPU dense. KILL TEST: offline duplicate of killed + no payoff. PAYOFF/COST: DERIVED zero/negative;
TTFT. KILL.

## P17 — E-cores do reads and repacks — KILL
TAG: EXACT. All premises fail: reader threads self-assign P-core QoS (SsdReaders.cpp:233-235
QOS_CLASS_USER_INITIATED, 32 readers) — duplicate of killed D18; repacks are GPU Metal kernels not CPU work
(MoE.cpp:341-345 moe_expert_load; CPU only does raw copies ExpertStore.cpp:469-477); no CPU SME path in splash-exact
(experimental one default-off, already P-core QoS); only 4 E-cores exist so demoting 32 readers lengthens the 0.69 s
read wait. KILL TEST: offline premise check + duplicate. PAYOFF/COST: DERIVED ceiling ≤6%, realistic negative; TTFT.

## P18 — HC BF16 GEMMs at dense-tile rate — KILL
TAG: EXACT. Premise false: HC down/up are requantized Q8_0 at load (GgufImage.cpp:434-446,123-134) — no BF16
GEMMs exist (same as D01). HC-down Q8_0 GEMM already runs 6.089 TFLOPS at M=2048 (~87% of dense 7.0–7.2)
(63-fable-experiments/evidence/e2/summary.txt:26); HC bucket is only 0.389/11.888 s = 3.3% of GPU work
(PREFILL_LOG.md:134-135). The HC-down prefill GEMM alone is already 0.5752 s < the claimed 0.8 s floor.
Copy-on gap (3.81 TFLOPS) is staging overhead owned by P19/S3. Only HC speedup (split-K 0.173 s) is a separate,
non-EXACT idea. KILL TEST: offline census + TFLOPS → 0 P18-specific gain. KILL.

## P19 — Finish S1 + S3 — KILL
TAG: EXACT. Stale restatement of PREFILL_LOG GUESSes; both already KILLED in spec 65. S1: all kernel variants
bitwise-correct but failed ≥6.2 TFLOPS gate (best 6.01); S1c attributes the 4.94 TFLOPS gap to
fragmentation/dispatch/occupancy (max ~0.6 s toward ~5.7, NOT 7 TFLOPS/1.4 s); only shipped derivative S1d2 gave
−0.2 s at ~80% of the +500 MB budget (65/evidence/s1a/s1a-summary.txt:78-81; s1c-summary.txt:54-73; tasks.md:3,12-15).
S3 staging-repack overlap measured +149/+216 ms SLOWER, killed (tasks.md:44-48; s3b-report.md:125-127).
KILL TEST: offline duplicate of killed work. PAYOFF/COST: GUESS falsified; real −0.2 s (S1) / negative (S3). KILL.

## P20 — Overlap last chunk tail with decode warm-up — KILL
TAG: EXACT. Premise fails: drafter capture is ALREADY inside the prefill command graph (Runtime.cpp:1961-1963
`addDraftContext` per chunk), first-token sampling too (:1974-1977,1987); first verify is after first emission so off
the TTFT path (dflash-round-30tps/plan.md:47-50). Recorded phase breakdown has `first_sample_drafter = 0.0 ms`
(59/t2/t2_breakdown.md:10-17). No warmup/compile stall (42-ttft-gap impl:6); host gap 0.25–0.75 ms/pass.
KILL TEST: offline code/phase data → nothing to overlap. PAYOFF/COST: DERIVED ≤0.0 ms (<0.03%); TTFT. KILL.

## P21 — Read each expert once per layer for whole prompt — KILL
TAG: EXACT. Duplicate of killed spec-65 S1d whole-prompt unchunk (`SPLASH_PREFILL_MERGE_CHUNKS`). The 328 MB figure
counts ONLY residual streams; true full unchunked MoE scratch MEASURED +617.10 MB at paste5k (1.23× cap) and
+1,267.00 MB at paste8k (2.53× cap) vs +500 MB cap (`65-.../evidence/s1d/summary.txt:3,9-12`; s1d-report.md:44-70).
Root cause is MoE scratch scaling with rows, not streams; lending evicts ~640/4,187 slots → SSD thrashing. Bitwise
identity PASS 6/6 (not the problem). Even P26's +1 GB is below 8k's +1,267 MB. KILL TEST: offline memory-cap
arithmetic already measured. PAYOFF/COST: MEASURED memory over cap; throughput unproven/contradicted. KILL.

## P22 — Use decode arena's resident experts first — KILL
TAG: EXACT. Already live: resident experts reuse slots (ExpertStore.cpp:401-420), read-ahead groups staged before
demand groups (:499-523), next-block reads streamed while GPU runs current block (:1117-1124). Read-wait ceiling
≤0.69 s/12.27 s = 5.6% (PREFILL_LOG.md:6-8), SPLASH_LOAD_TRACE measured 400–507 ms (≤3.7%); long chunks touch 433/512
experts so resident set nearly useless (49 slots/layer). Identical resident-first double-buffer built in spec 49 →
no gain at allowed memory, gain only at +660 MB (over cap). KILL TEST: offline trace-replay + duplicate.
PAYOFF/COST: DERIVED 0 gain at allowed budget; TTFT/pp/s; memory would rise. KILL.

## P23 — Before long paste, evict nothing useful — KILL
TAG: EXACT. Exact duplicate of spec 45 variant (a) / spec 70 R10a, built as `SPLASH_PREFILL_PROTECT_DECODE=N`
(ExpertStore.cpp:1080-1085). MEASURED dead in R0 (2 ABAB pairs, 4-turn, 10.7 GB): protect N=16 first-64 hit ≤2 pt,
median tok/s 8.65 vs 8.80 base (−0.15, inside spread), −6.9 pt gap persists, TTFT guardrail breached (+12.7%/+10.5%)
(wt-70-t14/out/R0-verdict.md:12-14,58,110,148-150). A longer paste increases forced evictions (worse).
KILL TEST: offline — existing measured duplicate. PAYOFF/COST: MEASURED negative; tg/s + TTFT. KILL.

## P24 — One-level Strassen-Winograd — KILL
TAG: WAIVER:quality judgment. Pure ALU-count cut (−12.5% multiplies) with MORE adds/byte traffic on dense GEMMs
already at 81–104% / 91–93% of the tensor ceiling (EXTREME_LOG.md:97, PREFILL_LOG.md:143) — no wall-clock headroom,
and even a 17.7% ALU cut is only an upper bound on these weight-bound fixed-tile kernels (SHORTLIST.md:61-64).
Grouped-quantized weights (Q8_0/IQ) cannot form Strassen S-matrices (scales don't add over codes) → large fp16 scratch
violating fixed-scratch/10.7 GB rule. Summation-order change breaks reassociate(off) determinism (the waiver's "tax").
Best-case ~0.62 s before added traffic → net ~0/negative. KILL TEST: offline. PAYOFF/COST: DERIVED negative, TTFT.

## P25 — Reclaimable page cache keeps paste experts — KILL
TAG: WAIVER:Cached Files. Premise false — a follow-up delta-prefills only NEW tokens, not the whole 46 GB paste
(59 spec.md:43-45; Cache.cpp:241-247, Engine.cpp:609-616; measured 51-new-token follow-up 2867 ms vs 391-token 6337 ms).
The 46.3 GB is the COLD paste5k number. Expert/weight reads use F_NOCACHE so a paste never warms the page cache
(WeightSource.cpp:45-47; SHORTLIST.md:128-135: warmed-at-demand delta=0). 46 GB > ~13 GB available Cached Files.
Duplicates D21/D27/P04. KILL TEST: offline code path. PAYOFF/COST: DERIVED ~0 TTFT; needs waiver; KILL.

## P26 — Raise cap +500 MB → +1 GB during prefill — KILL
TAG: WAIVER:memory. Direct duplicate of REJECTED "released-prefill arena growth" (SHORTLIST.md:33-41, verifier
ses_e0733620fffeTCzGp7V5riFY4p). The 10.7 GB config has configured_memory_limit_bytes=0 (69/t9/tenGB/BASE_1/
result.json:434); the configured==hardBudget gate (Bootstrap.mm:300-301) is false so the min() neutralizer zeroes
the growth — "changes nothing" in the real config. Also a ~+1 GB transient footprint (~11.5 GB) breaks spec 70 A2.
KILL TEST: offline duplicate + no-op + over-budget. PAYOFF/COST: GUESS, only an enabler for P27. KILL.

## P27 — Single group at 16k — KILL
TAG: WAIVER:memory. Duplicate of killed whole-prompt unchunk (spec-65 S1d `SPLASH_PREFILL_MERGE_CHUNKS`, and P21).
655 MB counts only residual streams; true full unchunked MoE+prefill scratch MEASURED +1,267 MB at 8k (2.53× cap),
scales ~2× to ~+2.5 GB at 16k (~5× cap, ~2.5× P26's +1 GB waiver). Lending evicts ~640/4,187 slots → SSD thrashing.
Payoff ≤~6% (expert wait 0.69 s) and only A/B was ~1.9% within 2.05 s spread. KILL TEST: offline duplicate + memory
arithmetic. PAYOFF/COST: MEASURED memory overrun; TTFT negligible. KILL.

## P28 — Apply P01/P02/P08 below 2048 — KILL
TAG: WAIVER:<2k rule. Needs waiver of firm spec-65 R-A4 user rule (short prompts must not change). Components: P02
already implemented AND its position-based gate already covers <2048 (no change left); P08 killed (≤0.089 s whole
kernel); P01 survives only as ~0.6–1% FLOP item with bitwise unproven, ~0.01 s on short prompt. Short-prompt TTFT is
SSD-load-bound (127-token chat 15–18 s), so gains invisible. KILL TEST: offline component cross-check → kill.
PAYOFF/COST: DERIVED/GUESS ~0.01 s; TTFT; needs user waiver. KILL.

## P29 — Fixed split-K everywhere — SURVIVES-NEEDS-LIVE
TAG: WAIVER:one-time shift (ALREADY approved in spec 59 spec.md:66-68 / tasks.md:224 — no new approval needed).
Same idea as spec 59 T4r (still OPEN) and PREFILL_LOG agent B #1; NOT a kill. Mechanism sound: a fixed K partition with
fixed split order (split_reduce.h:30-39) is chunk-invariant; current code uses M-dependent splits for ≤32 rows
(LinearGguf.cpp:345-349,577-586). Payoff DERIVED: paste5k TTFT −0.173 s, warm remainder-5 −150 ms, +8.5 MB partials;
strategically unlocks P09/P10 typeahead at any cut (8.2× Enter-TTFT prize). KILL TEST: offline mechanism/waiver/novelty
PASS; NEEDS-LIVE bitwise-across-M test (M=1..1664) + speed ABAB. PAYOFF/COST: DERIVED, TTFT; one approved answer shift.

## P30 — Measure gap to the floor first — KILL
TAG: EXACT. This IS "Profiling M1" — already executed and ranked. M1's census/verdict exists
(PREFILL_LOG.md:132-143: paste5k 12.27 s = 10.94 GPU + 0.69 expert wait + 0.64 unassigned; compute floor 9.0–9.9 s,
SSD ~9–9.7 s, best stack ~10 s; kill condition "per-layer sums ≠ 10.94±0.3 s" already exercised). Unified timeline
in spec 52 (impl notes:25-49,100-112: idle 4.16 s→0.35 s, ranked recoverable seconds), reconciled trace spec 58
(:47-66), X3 per-kernel table spec 64 (11.888 s busy, MoE 4.94 TFLOPS), E1 SSD bytes, CPU gap — all on disk,
synthesized to a ranked recoverable-seconds list. Only paste16k unmeasured (assigned to spec 65 R-A1, needs live).
KILL TEST: offline duplicate of completed work. PAYOFF/COST: GUESS, no direct speed change; cost = redundant profile.
