# Extreme-gain agent wave — 60 agents (30 decode + 30 prefill), 2026-11-20

Mandate: aim ≥30% (ideally 2×), each idea with a model-free falsification test; explicitly flag and quantify
any standing rule that must be waived. Read-only agents: no shell/build/model/GPU, no edits. All reports are
summarised here (dense). Nothing here is implemented. Companion files: `LOG.md` (first 20 decode agents),
`PREFILL_LOG.md` (first 20 prefill agents), `SHORTLIST.md` (small-test verdicts).

## Headline result

**One candidate passed a CPU τ test — but its throughput impact is UNMEASURED and the original spec gate
may KILL it:** resident-expert self-drafting (Xdecode-02 idea 3 / `splash-self-draft-resident`).
τ 2.84 → 5.53 (1.94×) at W=8 is a **tokens-per-cycle ratio with a MODELLED proposal**, not a tok/s result.
Exactness self-test PASS (1.1e-13); random-resident sabotage 1.94×→1.31×; q_res modelled as (1−ε)p+ε·DFlash
with ε=0.79×(1−coverage), break-even model error κ≈1.8×. CRITICAL CAVEAT (Xprefill-29 final close): the
step-time cost of the drafter was NEVER counted. Self-drafting runs the target model over resident experts for
each draft token (≥8 extra forwards at block 8), and `splash-self-draft-resident/spec.md:28-31,41` requires a
step-time projection, sets the KEEP gate at *projected ≥22 tg/s*, and lists "can one resident-only forward be
<15 ms?" as open; `plan.md:8` notes it "doubles GPU work per step." Until a step-time figure exists, read this
as "τ 1.94×, throughput unmeasured — possible KILL," NOT as a ≥30% speed win. Verifier `ses_e0716092fffenzDdZJniJwGC3w`,
report `verify70/v16/out/result.md`.

**Everything else that claimed ≥30% either (a) is already deployed, (b) moves work into typing time
(user-visible TTFT only), or (c) requires waiving quality/memory.** The cleanest consolidated statements:
- Decode stack of all exact small levers: **+0.2% measured, +4.9% generous ceiling** (Xdecode-30).
- Prefill cold stack (7 exact levers): **4–6%**; all exact ideas together 15.3%; floor 43% unreachable
  (Xprefill-20). Best new defensible target: MoE GEMM efficiency 1.0–1.4 s (Xprefill-23).
- Prefill +31% perfect-overlap stack (17.65→13.47 s) was MEASURED but is already default-on since spec 55
  (Xprefill-03). Fan-in −47% (892 tok) already deployed. Typeahead 8.2× already deployed and ON by default,
  but user-visible TTFT only, work moved into typing time, and 73 ms of the 8.2× came from a broken answer
  (Xprefill-23).
- 10.7 GB → +30% decode needs ~+5 GB arena (to ~15.7 GB) or a quality waiver (Xdecode-09/28).

## Decode agents (30) — condensed

1. Tree layouts: naive multi-candidate saturates; best idea = siblings in 3 idle lanes chosen for expert-set
   overlap, gate bytes(4 lanes) ≤1.5× bytes(1 lane); sequential stopping + R-rows only +1–5%.
2. Drafter no retrain: **resident-expert self-draft VERIFIED 1.94× τ** (see headline); edge-table tail reseed
   +0.3–0.8 τ but needs a second target forward; tree in idle lanes byte-flat gate; proof no reuse-only exact
   change reaches 30% without a waiver.
3. Belady gap: row-persistence-weighted retention (AUC test ≥0.58), per-key reuse-period EWMA (CV ≤0.8),
   one global byte pool (0–6 pt), decode-quarantine tier (+2–4%). Full 21 pt offline-only; minimum waiver +4 GB.
4. Halve SSD bytes: IQ3_S scale-demultiplex (−7..−21% bytes, byte-check TEST RUNNING as v17), lossless slot
   compression (+30–60% if entropy ratio <0.75), top-k 10→6 (quality waiver), blob interning.
5. Persistent kernel: one command buffer + reader-signalled events = +3–5% only (host gap 5.8 ms/cycle);
   pre-issue all 48 layers' reads = +35% but needs +52.8 GB residency (killed); spin-idle contested.
6. Cross-cycle shadow reads: +30% ceiling if ≥50% of 66 ms wait overlapped, needs +150–250 MB side arena;
   forked A/B lane state +43 MiB/lane; device-side acceptance kernel unlocks 48.4 tok/s ceiling.
7. Dequant: SIMD4 scale broadcast ≤5%, K-quant meta pre-shift ≤3%, fp16 transcode would need +9 GB and
   changes 82–88% of scale products (hard NO). No exact ≥30%.
8. Expert merge exact: shared expert folded as K+1 (+4–8%), duplicate-expert interning (+10–25% if any),
   top-k pruning +20% (quality waiver), shared-gate skip +3–4% (quality waiver).
9. Memory↔speed: +2.25 GB → +20–25%, +3.2–4.3 GB → +25–30% (to ~15 GB, user previously rejected);
   isolated pools +0.5 tok/s at same footprint. Belady gap causally unreachable.
10. Quality trade bound: proofreader top-8 +30–58% but changes 4–7% of tokens; top-k 10→6 +35–60%;
    3→2 bpw +40–60% diffuse damage; layer skip worst ratio. Best: proofreader if waiver allowed.
11. Occupancy: decode already 95% of 203 GB/s ceiling; all wave/SG/register sweeps inside noise; only
    ≥30% path = batch M≥2 GEMM (waives batch-1 rule).
12. Attention: split+reduce ≤0.03%, GQA already shipped 0%, window mask 0% (window==capacity), QSA pruning
    inexact; attention itself only 2.5% of step. No ≥30%.
13. GDN: state-seq store/reload removal 1–3%, one-cell-per-branch = 87.5% fewer state accesses and the
    enabler for τ+61% (needs bit-exact f32), cap-aware tail trim 1–4%.
14. Sampler: R-cap verified (v8), single-pass top-K −50% sampling work (≤2% end-to-end), sparse penalty
    (≤1%), fused argmax (greedy-only). No ≥30%.
15. Combine algebra: zero-weight slot elision ≤0.23% engine, column blocking ≤0.5%, fp32 tree KILL (inexact),
    shared/rejected already shipped. No ≥30%.
16. Coalescing: pre-aligned 3-bit state gives 3.6× GEMV but needs ~64 GB (killed); lm_head 4-byte alignment
    ≤5–10%; staging placement ≤2%; all same-byte changes ≤8% of GEMV.
17. Lane specialize: sibling branches τ+61% (gate bytes flat), 4-way row split +15–25%, idle-lane lookahead
    +25–55% (≤13 MB), parallel reveal-refine +31–68% gated. All DERIVED/GUESS, T(W) unmeasured (T8 stopped).
18. CPU scheduling: reader P-core split +30–60% IF E-core-resident, EDF queue +20–40%, persistent repack
    +0–25%; all need "no overhead margin" waiver, none measured.
19. Allocator: one shared byte arena +20% upper unproven (waives retained-pool rule), 48→1 host steps ≤4.7%,
    job pooling ≤3%. Zero-host ceiling +15.5%.
20. Parallel branches: sibling lanes CONDITIONAL +31% tok/s at flat union (+0.43–1.3 GiB if state copied);
    sequential trimming precondition; overlap-chosen siblings +10%; hard gate T(W) unmeasured.
21. Drafter residency: resident-only drafting +90–110% (passes ≥80% mass gate), Q2 drafter +1.8 GiB arena
    (waives no-lossy-transform), reveal-refine τ+67% (waives drafter postmortem), causal prefetch +30–50%.
22. Cross-turn: hot-set pinning 1.6× measured (recovers topic-switch loss, not new gain), oracle route replay
    up to 5× on repetition (needs route log), KV retention already shipped, token table <30% alone.
23. GPU residency: full residency needs +30.7 GB physically impossible; bank free bytes +5–6%; timing-aware
    prefetch at 6,209 slots 99.4–100% hits offline (throughput not measured).
24. I/O priority: page cache 30× bandwith ceiling but thrashes (memory waiver), defrag +22.8% live ALREADY
    APPLIED, 54% unused speculation net −5.4% when simply off. Dead ends listed.
25. Quality bound: R-best ratio but <30%, certified skipping 30.4% traffic gate UNMET, top-k and bpw damage.
26. Layer skip: top-k 10→6 +40% est (smallest damage ≥30%), 19/48 layers +30–35%, 12 layers +31–45%,
    attention-only +0.9% KILL.
27. Gap analysis: SSD demand wait 53% of cycle is the only ≥30% bucket; all causal policies captured 0–0.5 pt
    of the 21-pt Belady gap. Only multi-candidate yield has mathematical headroom, R7 gate likely NO-GO.
28. Meta one change: NO single small change reaches 30% (SSD ceiling 15.3 tok/s); only multi-candidate has
    headroom but gate likely NO-GO; forbidden shortcut (accept unverified) would break quality.
29. Format repack: expert-major +50% est, needs read microbench ≥3.5 GB/s; 4-byte trellis alignment startup-only
    (0.07 s); 3-bit repack lossy (13 of 16 bits dropped) KILL.
30. Stack ceiling: exact stack +4.9% generous ceiling; min waiver +5 GB or exactness.

## Prefill agents (30) — condensed

1. Halve math: dense at 81–104% of 8.30 TFLOPS ceiling; attention free = +26% <30%; key-split flash ≤26%;
   minimum waiver for ≥30% = bounded ULP drift (≤2 ULP) enabling pruning.
2. Halve bytes: lossless 1.016–1.019×, 42.1/46.3 GB unique → ≤9% dedup; IQ3 scale dedup ≤3.6%; blob interning
   needs ≥50% duplicates (unlikely); expert-major defrag +22.8% live already applied; real ≥30% is fan-in/
   chunk/typeahead, not read bytes.
3. Perfect overlap: carry-ahead+320+live-last MEASURED +31% pp/s (17.65→13.47 s) but already default-on since
   spec 55; ≤3% remains; short-prefill extension +30–45% PROJECTED with gate places≥2×72.
4. Prefix cache: exact hash-chained restore >2× when >50% shared (already delta-prefills); typeahead d≥33
   8.2× measured when broken, split-invariant at d≥33 (+35/+5 ms flag tax); tail page 0.2–1 s; hybrid
   1.4×; split-KV read already 0 ms on follow-ups.
5. MoE wave: row-cap family <10% exact; expert-major transpose +4.5% @8K; only ≥30% is storage repack.
6. GDN parallel: chunk-parallel ceiling ≤1.04×; TB 12→48 ≤1%; port to GLM KDA ≤5% E2E; ≥30% only typeahead.
7. Dense concat: exact ideas total 4–8%; all HC deletion ~11%; ≥30% impossible without fixed-K-order waiver.
8. Typeahead d≥33: 8.2× measured (broken identity), bitwise at d≥33, N8-1SG cuts flag tax +150→+46 ms;
   tokenizer gate for zero-remainder was KILLED (v14), d≥33 test RUNNING (v18).
9. Tail page: 0.2–1 s/follow-up (7–33% of warm40), needs exact length tag + sparse mask safety.
10. Scratch→slots: 0.119 GB state staging → +0.7% projected (ABAB×5 FAILED, net 0); 0.079 GB int8 codebook
    +0.5%; prefill scratch peak-only cannot fund slots; ceiling ≤+9% even harvesting everything.
11. Group chunks: fan-in 32→8 MEASURED −47% already deployed; 3→4 chunks 2→1 command for 8K, GUESS −25–40%
    paste8k, +129 MB scratch/chunk (memory gate).
12. CPU max: bitwise ceiling 2.18 s = 19.9% of GPU math; measured T21b2 −0.59 s (4.9%); CPU ≥3.3 TFLOPS
    needs +3.5–6 GB fp16 panels (7–12× over +500 MB).
13. Window 2×: exact clamp +5–6% @4k, +1.8% @24k (sliding slice 3.4–12%); full-layer windowing +38% @24k
    WAIVES no-quality-loss; chunk 1024→4096 +8–12% @24k.
14. Draft skip: truncated ring rebuild removes ~100 GFLOP per cache hit (30% of a 40-token continuation);
    window 2048→512 4× less draft work; all exact (target-only first token).
15. KV store: window store elision 40% of KV sub-phase (not TTFT), untracked page tables 3–8%, index elision
    long-context only; none ≥30% E2E.
16. Indexer share: fused block lists 2–7% whole prefill (≥30% of list-build slice), causal filter <0.5%,
    key band 1–3%, windowed indexer budget waives exactness.
17. KV format: int4 waives KV-quant+no-loss, ≤1.5–5%; split-prefill int8 has a live correctness bug
    (3,147× BF16 noise); KV tiering ≤10%.
18. Prefix compress: page-chained cache 2.21× warm-vs-cold already shipped; kept-lane 0.16 dlogit drift
    rejected; split-invariance unlocks 8.2× but +1.46 GiB if naive; SSD prefix tier 4.4–100× (other engine).
19. Meta: saliency initial-expert preload ≥30% cold (no waiver) cited from spec; two-phase route-then-compute
    34–71%; typeahead user-visible with waivers.
20. Stack ceiling: cold stack 4–6%; all exact 15.3%; 7.03 s floor needs +388 MB/100% utilisation; only
    user-visible typeahead ≥30%.
21. Quality trade: exact window clamp +1.1–1.3×; top-k 4 ~2× TTFT (needs fine-tune, damage unmeasured);
    IQ2_XS <1.3×; layer skip ~1.9× but severe.
22. Measurement meta: (see EXTREME wave final meta if arrived).
23. Deployed audit: only fan-in (≥250 tok) and typeahead clear 30%; carry+320+live bundle −23.7% (just under);
    split-invariant is a tax (+86–156 ms); new cold headroom ~17–20%; best target MoE GEMM 1.0–1.4 s.
24. Short prefill: carry-ahead extension ~60–75% Enter cut (derived), kept-lane 35% rejected (quality),
    expert pre-read 5–13%, zero-remainder falsified.
25. Byte ledger: (arrived after log write — see agent report in conversation).
26. Speculator verify width: (arrived after log write).
27. Self-draft prefill: (arrived after log write).
28. Final meta: (arrived after log write).
29–30. (final two agents — see conversation.)

---

## Additions after initial log write (all 30 prefill reports now in)

- Xprefill-22 (measurement meta): largest unmeasured bucket is follow-up Enter prefill (5.1 s recoverable at
  d=382); only ≥30% cold candidate is GROUP_CHUNKS 3→4 at 8k (−25–40%, +129 MB memory waiver). Router
  gguf_float_bf16_f32 has 55× actual/floor but only 1.3% of TTFT — explicitly a trap.
- Xprefill-26: speculative commit inside hidden prefill (match-rate gated, rollback needs ~118 MB), zero-remainder
  carryover (8.2× measured when identity broken, bitwise at d≥33), idle-lane tree verify (τ+61% derived).
- Xprefill-27: resident-only prefill proposal front-loads 30 GB reads, ceiling 44.5% (12.33→6.84 s), practical
  30–40% if proposal routing agreement ≥70%; wave-wise FFN 24–40% unmeasured; router predictor +20–25%.
- Xprefill-29/30: final close and meta agents — see conversation (no new verified ≥30% result).
