# w1-L02-cont — L02 (memory reshuffle into the arena) × contrarian stance

## Frame attack (the finding, before the records)

L02 assumes the arena's size is a live lever. The algebra says otherwise.

`tok/s = τ / wall_cycle`, `wall_cycle = G + B·(1−f)/R` (FACTS.md:131-133). Reshuffle
touches **only B**, through hit rate. Every other term is untouched: G (32.73 ms, and
shrinking staging actually *raises* it — >4 verify rows need 2 SSD rounds, `48…/implementation_notes.md:6-8`),
R (4.84 GB/s, ceiling 6.69, `FACTS.md:86,131`), f (page cache, frozen by user rule), τ (codebook
int8 measured flat, `43…/spec.md:5`).

Two FACTS numbers make 24.4 impossible for this lens:
1. **Belady @2362 = 74.2% hit → ≈19.7 tok/s** (`FACTS.md:36-38`) — an oracle policy at today's
   arena still misses 24.4 by 4.7 tok/s, and no causal policy reaches even a fraction of the
   21.1 pp gap (hybrid H=0…24 = LRU exactly, `FACTS.md:96-97`).
2. **Movable memory is 0 MB under spec 73's rules.** The ledger lists 0.125 GB codebook
   ("needs a sampled exactness proof") + 0.119 GB state staging ("feature loss") —
   `FACTS.md:61-62`. The first is barred by `spec.md:16` ("no change to quantisation or
   compression format"); the second loses a feature and is not output-preserving. Everything
   else is fixed or peak-only (`FACTS.md:50-62`; `48…/implementation_notes.md:6-14`).

Even granting both as free: +0.244 GB ≈ 122 slots ≈ +1.3 pp hit ≈ **+0.30 tok/s**
(DERIVED below). That is 2.5% of the required +12.2 tok/s, and below the ±0.2–1.0 tok/s
cross-run spread (`FACTS.md:12`). L02 cannot be a 2x path; at best it is a rounding error.

---

### IDEA 1 — Retire L02 as a 2x lever: the arena curve is flat and the transfer is not free
- lens / stance: L02 / contrarian (kill, with a bound)
- mechanism: Do not spend engineering on harvesting MB into the arena. The 10.7 GB arena is
  2362 slots × 2.006 MiB = 4.969 GB (`FACTS.md:53`, `69…/implementation_notes.md:143-145`).
  It sits ~298 slots above the cliff (one cycle needs ~2064 distinct (block,expert) pairs —
  `69…/implementation_notes.md:140-145`), so it cannot be *shrunk* either; hit collapses to
  10.7% at 1945 slots (`69…/implementation_notes.md:127-138`). Above it the curve is nearly
  flat: 2362→3000 slots (+638) buys only 53.0→59.8% LRU, slope 0.0107 pp/slot (MEASURED,
  `69…/implementation_notes.md:130`). To make LRU reach Belady@2362's 74.2% you need 4464
  slots, i.e. +2102 slots ≈ +4.1 GB — the repeatedly-rejected 15 GB config (`F8d-c:33`,
  live 14.45–15.9 tok/s at 15.1–15.9 GB, `F8c-c:35`). Separately, a harvested MB is not
  automatically a usable slot: slots are 2.006 MiB, tile-ordered repacked (`31-direct-arena-reads`
  KILL, `F8c-b:43-44`), and the grow→shrink churn itself costs (D23 +0.39 inside spread,
  peak +1.8 GB, `F8d-c:34`; floor-40 slot tables cost +20–23% TTFT, `48…/implementation_notes.md:50-53`).
- exact because: no code change is proposed, so greedy tokens and the sampling distribution
  are unchanged by definition. Any *future* reinvestment must keep the repacked IQ3_S slot
  bytes bit-identical — the direct-arena-read kill shows raw bytes are not equivalent (`F8c-b:43-44`).
- memory delta: 0 MB (admissible); +0.244 GB hypothetical if both barred items were granted —
  stays ≤10.7 GB only by moving, and the 15 GB option is forbidden outright.
- gain arithmetic (DERIVED, flags-on relation 14.76 + 0.142·MB/token from `FACTS.md:20-25`;
  hit→reads = 409/token × (1−hit), avg read 2.405 MB from `FACTS.md:14,70`):
  - +122 slots (all ledger-movable MB): hit 52.0→53.3% (+1.30 pp), reads/token 196.5→191.0,
    −12.8 MB/token → −1.82 ms/token → 81.85→80.03 ms → **12.49 tok/s (+0.30)**.
  - +38 slots (output-exact codebook only): +0.41 pp → −4.0 MB/token → **12.30 tok/s (+0.11)**.
  - +594 slots (dense Q6_K→Q4_K, ~−1.19 GiB, `F8a-a:68`, forbidden): +6.33 pp → −62.3 MB/token
    → **13.70 tok/s (+1.51)** — still not 24.4, and it breaks the no-quantisation rule.
  - +2102 slots (4464 total): **19.78 tok/s** (DERIVED; matches FACTS' 19.7 oracle figure) —
    requires +4.1 GB and still misses 24.4. Live 15 GB tops out lower (~15–16) because G grows.
  Needed for 24.4 at τ 2.055 is 41.0 ms/token (`FACTS.md:32`), i.e. −40.85 ms/token;
  reshuffle buys at most −1.82 ms/token (DERIVED), 4.5% of the requirement.
- dead-list check: closest kills — `F8a-a:93` (34 memory split: −79 MB achievable vs −250 MB
  gate, tg/s −1.5%/−0.8% inside spread), `F8b-a:22-25` (48 harvest/slot-table/arm C: arm C
  failed 5-pair retest C/A 0.986), `F8d-b:32` (D26: need free ~4.1 GB, reclaim ≤1.9 GB),
  `F8e-a:48` (exact reclaim 0.42 GB ≈ 4 slots → +0.3–0.6 tok/s on 14.2, below noise),
  `F8d-c:16,34` (D06/D23: footprint −40 MB noise / +0.39 inside spread). Changed condition
  since the kills: the 2362-slot curve is newly available, but it only *confirms* the flat
  slope; no new movable MB appeared. Nothing to revive.
- cheapest offline test: extend `69…/bench/analyze_routes.py` (input
  `69…/evidence/t3/oracle/routes.jsonl`) to sweep 2362→2484→3000 slots, report LRU hit and
  unused-prefetch bytes; kill condition is hit(2484) ≤ 54.5% or unused-prefetch bytes
  non-decreasing with capacity (more arena gives read-ahead more room to waste). Sabotage by
  inverting LRU (evict MRU) must move the hit column — the spec-17 inverted-Belady sabotage
  (0.03%) is the pattern (`F10-a.md` sim17 row).
- confidence: **high** — the capacity curve, the ledger, and three independent kills are all
  on disk, and the ceiling (+0.3) is 40× below the needed gain.

### IDEA 2 — FACTS.md mislabels the drafter codebook: it IS output-exact, and the real saving is 79 MB not 125 MB
- lens / stance: L02 / contrarian (correct the ledger — the correction *shrinks* the prize)
- mechanism: `SPLASH_DRAFT_CODEBOOK_INT8=1` (commit dbfa39a) quantises the two BF16 selector
  codebooks (`DraftCheckpoint.cpp:90-91`). Spec 43 measured **−79 MB footprint, exact,
  tg/s −1.5% (noise), τ roughly unchanged** (`43…/spec.md:5`, echoed in `F8b-b:7`). This
  contradicts `FACTS.md:61-62` ("−0.125 GB, needs a sampled exactness proof" /
  "sampled exactness unproven"). The exactness proof is already in the kernel: acceptance is
  `u·q < p` (`sampling.metal:1648-1669`) with the target draw as the correction token
  (`finish_acceptance`, `sampling.metal:1631-1640`); rejection-corrected speculative
  sampling reproduces the target distribution for **any** proposal q, so changing q by
  int8-quantising the drafter cannot change the output distribution, only acceptance.
  Greedy compares draft id to target id (`accept_greedy_lane`, `sampling.metal:1822-1830`).
  Note the conflict rather than silently building on it: `spec.md:16` forbids changing the
  quantisation format, so this is inadmissible as written even though it is output-exact.
- exact because: standard speculative-sampling rejection correction; additionally greedy
  identity is a direct id comparison. Both are already measured, not assumed (`43…/spec.md:5,7`).
- memory delta: **−79 MB MEASURED** (`43…/spec.md:5`), vs FACTS' unlabelled −125 MB; if
  reinvested, +38 slots..Component = drafter selector codebooks; total stays ≤10.7 GB.
- gain arithmetic (DERIVED, same relation as IDEA 1): +38 slots × 0.0107 pp/slot = +0.41 pp;
  reads/token 196.5→194.7; −4.0 MB/token; ×0.142 = −0.57 ms/token; wall 81.85→81.28 ms
  → **12.30 tok/s (+0.11, +0.9%)**. τ unchanged (MEASURED, `43…/spec.md:5`). Even if FACTS'
  125 MB were correct, +60 slots → +0.17 tok/s — still noise.
- dead-list check: `F8b-b:7` (43 int8 codebooks: memory win only, not deployed), `F8a-a:93`
  (34 memory split KILL), `F8e-a:49` (af4g64 codebook compression: 1.9117 vs 1.9126 accepted
  tok/cycle, within −1%, saves ~190 MB). Changed condition: none. This record exists to stop
  the coordinator from writing "−0.125 GB needs proof" into gain arithmetic; the proof exists
  and the number is smaller.
- cheapest offline test: no model — read `DraftCheckpoint.cpp:90-91` codebook dimensions and
  recompute Δslots = 79e6 ÷ (4738 MiB ÷ 2362) ≈ 38; run spec 43's existing greedy identity +
  sabotage test from disk. No new live run needed.
- confidence: **high** on exactness (kernel source + spec 43 measurement); **med** on 79 vs
  125 MB — likely footprint vs raw buffer bytes, not a contradiction in the measurements.

### IDEA 3 — Freeze the ledger: L02's only useful contribution is a do-not-touch list for h/R/f
- lens / stance: L02 / contrarian (reframe the lens as a negative constraint)
- mechanism: The frame says the only paths to 24.4 are h, R, f and wasted bytes
  (`FACTS.md:144-148`: h=1 + R=6.69 −12.4% = 23.1 tok/s). None depends on arena size;
  all are *threatened* by "reshuffle": expert staging 0.220 GB is needed for >4 verify rows
  (`48…/implementation_notes.md:6-8`); Cached Files ~3.7–3.9 GB may not grow (`spec.md:18`);
  GDN state staging 0.119 GB is the SSD state tier (`48…/implementation_notes.md:9-10`);
  prefill scratch 0.789 GB is peak-only and lending it was inert (D23, `F8d-c:34`).
  So the deliverable is a **freeze list**: do not harvest staging, do not grow Cached Files,
  do not drop the state tier, do not churn the slot table. Free MB should stay where it is or
  fund overlap, not slots. Caveat: h itself is unmeasured at 10.7 GB (`FACTS.md:148-149`);
  a traced stack run found the SSD at its ceiling inside demand waits but idle 22% of the
  cycle during GPU compute (`spec/splash-ssd-fill-gaps/implementation_notes.md:21-26`), and
  the single-command-buffer structure blocks filling it (`w1-L17-inte.md`, `Qwen4Steps.cpp:488-492`).
- exact because: no code change; every frozen buffer is required to keep the current exact
  verify path (multi-row staging rounds, prefix-state rollback, resident KV). Removing any of
  them either changes tokens or loses a feature.
- memory delta: 0 MB (freeze). Hypothetical harvest −0.22 to −0.34 GB, but each item has a
  measured kill (see dead-list) — so the honest delta is exactly zero.
- gain arithmetic (DERIVED from `FACTS.md:136-145`): Belady alone = 19.0 tok/s, h=1 = 14.7,
  SSD 6.69 = 15.3, −12.4% wasted bytes = 13.2; the combination reaching 23.1 contains
  **no arena term**. Reshuffle's own ceiling is +0.30 tok/s (IDEA 1). Preserving the buffers
  that enable h/R/f is worth an order of magnitude more than 38–122 extra slots. This is a
  bound, not a measured gain: h's realisability at 10.7 GB is NOT MEASURED.
- dead-list check: D06 (`F8d-c:16`: −449 MB reserved → footprint −40 MB, tok/s +0.05 inside
  spread), D23 (`F8d-c:34`), 48 staging/scratch (`F8b-c:21`, `F8b-b:21`), 69 R7 file-backed
  arena + mlock (`F8c-b:23-25`: 17 GB wired, −7% speed), 61 lossless exponent packing
  (`F8b-a:41`, ≤0.06 GB). All KILL; used here as evidence for the freeze, not revived.
- cheapest offline test: run the already-written `bench/ssd_duty.py` (spec 73 P0) on any saved
  `SPLASH_EXPERT_SLOT_TRACE` `.slots.jsonl`; **none found on disk** (NOT FOUND) — so this is
  the one gate that needs a live capture. The offline deliverable is the kill threshold:
  if SSD busy ≥90% inside waits, h≈1 is unattainable and the 23.1 forecast collapses.
- confidence: **high** that reshuffle is not the path; **med** that the freeze list wins
  anything by itself — it is a constraint on other lenses, not a gain source.

## Bottom line to the coordinator
L02 contributes **0 MB movable under the stated rules** and a DERIVED ceiling of **+0.30 tok/s**
(all ledger MB granted) — i.e. **12.5 tok/s**, not 24.4. Do not put an arena-growth stage in
PLAN-2X. Do correct `FACTS.md:61-62`: the codebook exactness proof already exists and the
measured saving is 79 MB, not 125 MB. The only rule-bend that materially changes the arena
(dense Q6_K→Q4_K) is forbidden and still lands at ~13.7 tok/s; the previously-refused 15 GB
config (~+4.1 GB) lands at ~15–16 tok/s. No single memory/quantisation rule-bend reaches 24.4.
