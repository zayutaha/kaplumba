# Implementation notes — spec 74

- 2026-11-21 created by the coordinator from spec 73 PLAN-BEST-EXACT Stage 1.
  - User confirmed: Python tool OK, in-place OK.
  - History: `SPLASH_PACKED_MERGE=1` on the tensor-major file was slower (11.95/11.52 vs control; 69 notes:335-340).
  - The 69 rebuild tool loops tensor, then expert (`69…/bench/rebuild_packed_experts.py:47-52`).

## 2026-11-21 T1 + T2 (worker, Sonnet)
- T1 evidence: `evidence/t1-layout.md`. No engine change needed. New facts vs plan: idx tensor order per block is
  down, gate, up (so expert-major z order = idx tensors `1,2,0`); max block region is 1.384 GB (journal space), not 1.2.
  Last region's aligned end is 14,336 B past today's file size (file ends unpadded); tool pads in forward and truncates
  in reverse so reverse(forward(x)) is byte-identical (size included).
- T2 files: `bench/repack_expert_major.py` (modes hash|forward|reverse|verify, `--dry-run`, `--reapply`),
  `bench/test_repack.py` (17 tests, synthetic 3 blocks x 8 experts, odd sizes, ~2 MB each).
  Commands (from `bench/`): `S74_TMP=<scratch dir> python3 -W ignore test_repack.py` -> `Ran 17 tests ... OK` (~25 s).
  Real-idx Plan check (no hashes needed): `Plan(load_idx(real idx),512,[1,2,0],'tensor-major','expert-major')` ->
  48 blocks, end 51153731584, tail tensor-major 51153717248 (== current file size), expert-major 51153719296.
- Deviation from plan/R3: instead of a single atomic idx swap at the end, the tool atomically rewrites
  experts.idx after EVERY verified block (blocks 0..b new, rest old), so idx is always valid for every block except
  the one inside its write window (state phases journaled..verified). The original idx is saved once as
  `<prefix>.idx.tensor-major` (reverse saves `.idx.expert-major`). Engine still must not run during repack
  (WeightSource::checkUnchanged also trips on size/mtime change). Tool never touches the .bin before the journal
  is fsynced, renamed and hash-checked against --hashes (a wrong/stale hash file stops it before any write).
- Resume rules: state.json {completed, block, phase, journal_sha}; phase None -> re-journal (bin untouched until
  state=journaled), journaled -> rewrite from journal (journal sha re-checked), written -> verify, verified ->
  finish. A failed verify leaves phase `written`; `--reapply` rewrites the block from the journal again.
  Padding is rewritten as zeros (the real file's padding is zero holes from the 69 rebuild).
- Not covered / honest limits: fsync durability under real power loss is not testable here (F_FULLFSYNC is used on
  macOS, best-effort); hard-kill is only tested for one phase via subprocess (`os._exit(137)`), other phases use an
  in-process injected exception. Page-cache effects (F_NOCACHE set best-effort) untested at 51 GB scale: T4 must
  watch memory. Real run needs >= 1.384 GB free beside the .bin plus the idx copies (tool checks free+1 GiB).
- Sabotage results (copies of the tool in scratch, `REPACK_PATH=<copy>`; original untouched; all 17 pass on the
  real tool). Failing tests and observed message:
  - S1 swap experts 0/1 in expert-major placement: 6 FAIL (roundtrip_and_layout, nonzero_start, crash matrix,
    double_crash, hard_kill, verify_catches...) `AssertionError: 0 != 196608` (gate e1 dst != prev end). NOTE the
    hash check alone does NOT catch this (placement and idx stay self-consistent); the adjacency assertions do.
  - S10 CLI default `--order 0,1,2`: test_hard_kill_subprocess fails `0 != 98304` (down not after up). In-process
    tests pass the order explicitly, so only the CLI-default test covers it.
  - S2 hash compare disabled: test_verify_catches_corrupted_byte_after_write (`RepackError not raised`) and
    test_wrong_hashes_refuse_before_any_write FAIL.
  - S3 resume ignores phase journaled (re-journals from half-written bin): crash matrix, reverse matrix,
    double_crash ERROR `journal-vs-hashes: HASH MISMATCH block 1 ...`; corrupt_journal and hard_kill FAIL.
  - S4 padding written as 0xAB not 0: roundtrip_and_layout, reverse_of_forward_is_identical, reverse crash matrix
    FAIL (bytes differ at padding).
  - S5 dry-run does the work: test_dry_run_writes_nothing and test_dry_run_cli FAIL (snapshot differs / no
    'nothing written').
  - S6 per-block idx rewrite removed: 6 FAIL + 2 ERROR (idx never expert-major; reverse says `idx is not in
    expert-major layout`).
  - S7 journal sha check removed: test_corrupt_journal_refused_and_file_untouched FAILS (`"journal 1 is corrupt"
    does not match "verify: HASH MISMATCH block 1 tensor 0 expert 0"`): the per-block hash verify still catches the
    corruption, but after the bin was already overwritten, which is why the journal check matters.
  - S8 journal-vs-hashes gate removed: test_wrong_hashes_refuse_before_any_write FAILS (error message comes from
    verify after the write instead of before).
  - S9 reverse truncate removed: test_reverse_of_forward_is_identical and reverse crash matrix FAIL (file is 14336 B
    too long).
  - S11 write reads old bytes from the bin instead of the journal: 9 ERROR + 3 FAIL (data destroyed in place).
  Not sabotage-tested (so NOT claimed): fsync ordering/durability; free-space check; `--reapply` beyond the one
  happy path in test_verify_catches_corrupted_byte_after_write.
- Scratch files under .../scratchpad/s74 deleted. Nothing staged or committed; tasks.md not edited.

## 2026-11-21 13:04 T0 Gate 0 (coordinator) — evidence/gate0
- Command: `sh bench/live.sh gate0` (gpujob; assert_config PASS ×5: 2362 slots, 4738 MiB arena; packed experts 73,728).
- BASE sampled tg4 run medians 11.38 / 10.12 / 11.49 → **median 11.38** (per-turn 9.61–13.57; turn 3 is always high
  12.6–13.6, turn 4 always low 9.6–10.4). GREEDY 11.62. TRACE 10.55. fp_steady 10.70 GB, peak 11.62, file cache
  4.22–4.33 GB, swap flat at 1.97 GB (pre-existing; another app).
- SSD (P0 convention `--fast-gbps 6`, split_fast6.txt): physical 746.6 MB/cycle (P0 742), **rate while busy 4.13 GB/s**
  (P0 4.25), busy 0.876, idle 25.6 ms (seam 11.0). The default threshold of 12 gives 4.85 GB/s / 879 MB — do not mix
  the two conventions.
- R6 thresholds vs this Gate 0:
  - tg/s ≥ 11.86;
  - rate (fast6) ≥ 4.32 GB/s;
  - greedy text identical to evidence/gate0/greedy/GREEDY_1/result.json.
- Noise: the run-median spread is 1.37 tok/s, more than 2× the +0.48 gate. T5 must compare per turn (same seeds) and
  probably needs more reps or A-B-A.

## 2026-11-21 T1b (worker): FAIL, T3 skipped per coordinator rule
- Tool: `bench/p1b_bench.py` = copy of `73-decode-2x-verified/work/p1b/p1b-a/p1b_bench.py` (no other helper imports;
  reads the 73 trace.slots.jsonl for visit selection). Changes: replay now takes units; new arms FARU (1 visit = 3
  separate F_NOCACHE preads of the 3 projections at their TRUE offsets, issued back to back by one worker) and NEAR1
  (same, but 3 separate ~0.7 MB preads at ADJACENT offsets from the gate offset; NOT one merged 2.1 MB read). FAR/NEAR
  as before (each read its own request, K=7 in flight, 8 threads). 3 interleaved rounds FAR NEAR FARU NEAR1, then
  SABOTAGE; all visits disjoint, mincore before/after every arm; 14.2 GB read; budget per arm ~1.1 GB.
- Command: `cd bench && python3 p1b_bench.py > ../evidence/t1b-run1.txt` (~minutes; file read-only; box idle: only
  idle gpurunner.py daemon present, no model).
- Result (GB/s busy, median of 3 per arm): FAR 4.487 (spread .131), NEAR 4.762 (.028), FARU 4.495 (.079),
  NEAR1 4.485 (.043), SABOTAGE 4.497. Ratios: NEAR/FAR 1.061 (per pair 1.082, 1.054, 1.064), NEAR1/FAR 0.999,
  NEAR1/FARU 0.998, SAB/FAR 1.002. Residency 0.00% before and after every arm: NO void arm (the 3 separate 0.7 MB
  reads fixed the F_NOCACHE leak). VERDICT per T1b rule: FAIL (NEAR1/FAR 0.999 < 1.06).
- Interpretation for the coordinator: with the same request structure (3 sequential preads per visit, 7 visits in
  flight) adjacent-offset reads are exactly as fast as the true far offsets (FARU == NEAR1). The 1.061 gain seen in
  NEAR comes only when the 3 adjacent reads are separate concurrent requests (they are consecutive in the request
  list, so ~3 neighbours are in flight together); it is borderline (threshold 1.06, spread .13 on FAR). The engine
  issues an expert's 3 projections as separate concurrent pieces (ExpertStore.cpp piece list, :1838-1848), which
  resembles NEAR, not NEAR1, so the live gain may be real but is ~6% at best on rate, i.e. the forecast
  (spec 73 PLAN S1a) is NOT confirmed by the pre-registered NEAR1 arm. Decision on the pilot is the coordinator's.
- T3 not started (rule: if T1b fails, skip T3). Nothing written under ~/.kaplumba/models. No commit/stage.

## 2026-11-21 T1b verdict (coordinator review)
- T1b FAIL per the gate:
  - NEAR1/FAR 0.999;
  - NEAR/FAR 1.061 (rounds 1.082 / 1.054 / 1.064) — adjacency helps only when the 3 adjacent reads are IN FLIGHT
    TOGETHER;
  - FARU ≈ FAR ≈ NEAR1 ≈ SABOTAGE.
- Engine issue order (coordinator read `ExpertStore.cpp:1828-1852`, `:3148`): without merge, a group's pieces are
  emitted projection-major (`emitPacked(z, …)` for z = 0, 1, 2 over all k experts). They are consumed in order by the
  reader pool (`parallel … readers->readers()`, :3148).
  - With ~10 experts/group (×3 projections, ~0.7 MB pieces) and 8 readers, gate_k and up_k are ~10 tasks apart and
    are usually NOT in flight together. So the shipped engine's pattern is FARU/NEAR1-like, not NEAR-like.
  - Expert-major layout ALONE is therefore expected to give ≈0. Getting NEAR's +6% would also need k-major emission
    (an engine change), and even then ≤ +6% rate ≈ +5% tok/s (11.38 → ~12.0), which is inside run noise (run medians
    10.12–11.49).
- Decision: Stage 1 as specified is STOPPED at its pre-code gate (spec 73 PLAN S1a). Nothing on disk was changed;
  T3/T4 were not run. Next step is the user's decision.
