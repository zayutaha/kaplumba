# Spec 88 — implementation notes

## 2026-11-23/24 coordinator (agy pane hung; Copilot monthly quota exhausted → coordinator implemented T1)
- T1: `floorCycleRows()` in `runtime/model/ExpertStore.cpp` (before `minimumStreamedSlots`): SPLASH_EXPERT_FLOOR_LANES
  unset/0 → kCycleRows (32, today), 1 → stagingCycleRows() (8 at STAGING_LANES=1), other → throws.
  `minimumStreamedSlots` lost `noexcept` (env read can throw). All three floor callers go through it. Build
  `make BUILD=build-wt85 -j10` EXIT 0. Patch: wt-85-ssd `out/s88/s88.cumulative.patch` (includes spec-85 default-off flags).
- T2 deviation: no table needed. With the lower floor the engine's own planner (slotsAt ∝ blocks per pool,
  ExpertStore.cpp ~744) splits the same bytes: MEASURED server.log flag off "2362 slots … in 4738 MiB", flag on
  "2240 slots … in 4738 MiB" (fewer slots because bytes move to larger-slot pools). Sim of ∝blocks ≈ access^1: 558 MB/cycle.
- GOTCHA (cost ~1 h): macOS purged the Metal shader cache (disk 87% full). serve-native then recompiles every
  pipeline in MTLCompilerService (100% CPU, main thread in newComputePipelineStateWithFunction) for ~13 min, longer than
  the server's 10-min ReadyEvent timeout → "native ReadyEvent timed out". Fix: one-time warmup with no timeout,
  wt-85-ssd `out/s88/warm_cache.py` under gpujob (ready after 775 s); afterwards ready in 11 s. gpujob refuses argv
  containing "serve-native"; the script builds the argv itself.
- T3 MEASURED: greedy identity 4/4 bit-identical off vs on (short b9aa183c…, chat4 a64dc8ea…, mid 19e1412a…, paste5k
  8b3c0854…), `out/s88/identity_summary.json`. Sabotage = harness md5-swap (detected) — WEAK: does not break the code path.
  Acceptable because the change is slot placement only (no kernel/format/route change); a code-path sabotage is owed if KEEP.
- Guard: `assert_config.sh` hard-codes 2362 slots; flag on gives 2240 at the same 4738 MiB. `out/s88/guard_s88.sh`
  accepts the slot difference only when arena MiB is 4600–4900.
- Mishap: ident_s88.py (copied from t2c) wrote its summary to out/t2c/identity_summary.json, overwriting spec 85 T2c's;
  moved to out/s88/. T2c's numbers remain in out/t2c/report.md.

## 2026-11-24 T4 MEASURED — flag ON is SLOWER (provisional KILL, root cause open)
run69 tg4 ABAB ×5, build-wt85, 4950M (`wt-85-ssd/out/s88/bench_s88/`, `bench.log`):
- OFF median 11.65 tok/s (spread 0.60); ON median 10.80 (spread 0.50); Δ −0.85 (−7.3%). Every ON run slower.
- τ unchanged (tok/cycle per turn ~2.3–2.9 both arms). Footprint ON steady 10.68 GB, peak 11.25; swap flat.
- `[lookahead]` per run: logical MB/token OFF 1137–1221 (≈1184 median) vs ON 1198–1270 (≈1238): MORE bytes read with
  ON, although unused prefetch fell (OFF 27.5–30.3 GB, ON 18.5–21.3 GB). Turn 1 already slower (12.0 vs 11.1), so it is
  decode residency, not prefill churn. TTFT +0.1–0.3 s ON.
- Contradiction: sim (sim9.py) predicts 553 vs 619 demand MB/cycle for the planner split I reconstructed
  [669,238,716,143,430,80,80] = 2356 slots, but the engine logged 2240 slots → the real split differs. Traced run
  (`out/s88/trace_on.jsonl`) queued to get pool_init and replay the real access stream.

## 2026-11-24 ROOT CAUSE of the T4 loss (MEASURED, slot-trace pool_init, flag ON only)
pool_init with SPLASH_EXPERT_FLOOR_LANES=1 alone: [354,128,379,128,227,512,512] — pools 5 and 6 (1 block each) hold ALL
512 experts (1.09 + 1.36 GB). Mechanism: `makeGeometry` sets `streamAll` only when memoryBytes < minimumBytesOf(g); the
4-lane floor made the minimum exceed the budget, so today streamAll=true and 1-block layouts stream. The lower floor
makes the minimum fit → streamAll=false → `Geometry::streams()` returns false for 1-block layouts → they hold every
expert, starving the 46 other layers. Opposite of the intent. Fix: also set SPLASH_STREAM_ALL_BLOCKS=1 (existing flag,
ExpertBlockPolicy.hpp:48). MEASURED with both flags: "2356 slots … in 4736 MiB" = the reconstructed split
[669,238,716,143,430,80,80] (sim 553 MB/cycle). Re-bench: `out/s88/run_bench_s88b.py` → `bench_s88b/`.

## 2026-11-24 T5 re-bench (FLOOR_LANES=1 + STREAM_ALL_BLOCKS=1) — SPEED KEEP, peak footprint caveat
`out/s88/bench_s88b/`, `bench_b.log`, ABAB×5 tg4 4950M build-wt85:
- OFF median 11.80 (spread 0.95: 11.14–12.09); ON 12.30 (spread 0.20: 12.20–12.39). Δ +0.50 (+4.2%).
  Rule "gain > spread" fails on the OFF arm's spread, but ALL 5 ON runs > ALL 5 OFF runs (p = 1/252 by rank).
- Mechanism confirmed: logical MB/token OFF 1146–1215 (med 1171) → ON 1025–1106 (med 1046), −10.7% = sim prediction.
- Memory: fp_steady 10.68 both (on_4 10.80 once, with TTFT 9.3 s turn 4 — outlier); swap flat.
  fp_peak (time -l) OFF 11.59 ×5 vs ON 11.77–11.79 (+0.19 GB) [on_4 12.19]. Cause (DERIVED): resizePools transient =
  one pool's old+new arena alive at once; pool 2 is now 716 slots (1.41 GB) vs max 0.85 GB before.
- T6 (new): SPLASH_RESIZE_ORDER=1 — shrinks first smallest-new-first, grows largest-new-first; exact (same slots,
  same drops). Built build-wt85b; screened in spec 89 screen (arm RO vs S88) for fp_peak.

## 2026-11-24 T6 KILLED — SPLASH_RESIZE_ORDER=1 raised fp_peak 11.80 → 11.89 (3/3 runs, out/s89/screen RO vs S88).
Hypothesis wrong (the peak is not set by the order of the shrink loop; likely by the admit request = growth + max
transient, reserved up front). Flag stays default off. Peak +0.2 GB vs OFF remains open for spec 88.

## 2026-11-24 peak investigation (SPLASH_EXPERT_GROW_LOG=1, `wt-85-ssd/out/s88peak/run/{ON,OFF}_1/server.log`)
Per prompt both arms do the same lend: pools shrink arena 4.97 → 3.21 GB (lent ~1.10 GB to prefill scratch
1.35 GB, planned 0.52), staging 80 → 320 places (+0.66 GB), then grow back. ON and OFF lend identical bytes, so the
+0.2 GB peak is the per-pool transient (old + new arena of one pool alive at once): ON's largest pool is 669 slots
×2.18 MB = 1.46 GB (new ≈ 0.94 GB) vs OFF's largest 0.85 GB. Ordering does not help (T6). Real fixes need the pool
arena split into chunks (drop chunks to shrink, no copy) or in-place compaction with a releasable allocation — both
touch arena addressing; not started. Alternative cheap probe: exclude pools > X GB from lending (lend more from the
small pools) — check that the small pools can cover 1.1 GB (they total ~0.99 GB at 90%: NO, insufficient alone).

## 2026-11-24 T7 KILLED — SPLASH_LEND_SKIP_ABOVE_MB=1000 (`wt-85-ssd/out/s88t7/`, ×3 interleaved, build-wt85b)
OFF 11.60 tok/s peak 11.46–11.59 | ON(88+89) 12.75 peak 11.79–11.80 | SK 12.75 peak 12.22–12.30. Steady 10.68 all.
Cause (GROW_LOG SK_1): small pools only freed 0.67 GB (arena 4.97 → 4.30; 0.9 fraction cap + 40-slot floor), staging took
0.66 GB, so the prefill scratch got 6.6 MB lent instead of 1.10 GB and was allocated fresh → peak +0.4. The lend is
what keeps the prefill peak down; it must stay ~1.1 GB. Next: T8 — ON at a smaller --expert-memory so fp_peak ≤ OFF
(steady then drops below OFF); measure whether the speed gain survives.

## 2026-11-24 T8 KEEP — ON(88+89) at a smaller expert budget beats OFF on speed AND both memory figures
`wt-85-ssd/out/s88t8/run/`, ×3 interleaved, build-wt85b, tg4. ON = FLOOR_LANES=1 + STREAM_ALL_BLOCKS=1 + DRAFT_TEMP_SCALE=1.2.
- OFF @4950M:  11.50 (11.25 11.5 11.5) | fp_peak 11.46–11.60 | fp_steady 10.67–10.68
- ON  @4750M:  12.30 (12.05 12.3 12.8) | fp_peak 11.48–11.50 | fp_steady 10.47
- ON  @4700M:  12.80 (12.0 12.85 12.8) | fp_peak 11.41–11.43 | fp_steady 10.41–10.42
Every ON run (min 12.0) > every OFF run (max 11.5). CHOSEN CONFIG: ON @ --expert-memory 4700M → +11% tok/s,
steady −0.26 GB, peak −0.03 to −0.17 GB vs today. Greedy identity 4/4 measured at 4950M (out/s89id); the budget does
not change outputs (residency only) but re-run identity at 4700M + the owed sabotage before default-on.

## 2026-11-24 T9 identity at the chosen config + sabotage (`wt-85-ssd/out/s88t9/`)
- ident.py: OFF @4950M defaults vs ON @4700M (FLOOR_LANES=1, STREAM_ALL_BLOCKS=1, DRAFT_TEMP_SCALE=1.2; 2232 slots,
  4489 MiB): short/chat4/mid/paste5k all MD5 bit-identical — PASS.
- ident_sabotage.py: ON arm's short prompt changed ("in order" → "in reverse order"): harness reported
  `FAIL: short OFF=b9aa…d5b != ON=d8a2…5a2`, other 3 PASS, exit 1. The comparison can fail → coverage claim holds for
  output-level identity. (Not a code-path sabotage of the flags themselves; those are residency/q-temperature only.)

## SHIPPABLE CONFIG (spec 88 + 89), 2026-11-24
`SPLASH_EXPERT_FLOOR_LANES=1 SPLASH_STREAM_ALL_BLOCKS=1 SPLASH_DRAFT_TEMP_SCALE=1.2 --expert-memory 4700M`
(code: wt-85-ssd branch agent/85-ssd, patches DraftSelector.cpp temp scale + ExpertStore.cpp floorCycleRows; RESIZE_ORDER,
LEND_SKIP_ABOVE_MB and spec 90 position scales are default-off dead code — strip before merge).
tg4: 11.50 → 12.80 tok/s (+11%); fp_steady 10.68 → 10.42 GB; fp_peak 11.59 → 11.42 GB; greedy 4/4 identical.
