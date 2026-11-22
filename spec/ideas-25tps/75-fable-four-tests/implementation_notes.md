# Implementation notes — spec 75

- 2026-11-22 created by the coordinator after the Fable review: spec 73 `FABLE-PROMPT.md`, two answers pasted by the
  user. Fable's corrected realistic exact ceiling is ~14.5–16.5 live. The user asked for the 4 tests to be run by agy.
- T1 (Haiku) reported KILL, but its absolute numbers are INVALID. It calibrated "fixed R=8 = 745 MB", which assumes
  sampled cycles verify 8 rows. The shipped launcher sets `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1`
  (`~/.kaplumba/bin/splash-chat:37`), so production ALREADY picks rows adaptively (≈2.3 rows/cycle, FACTS:15).
  `rows: 8` in the routes and trace events is the tile width (gate0 trace: all 17,568 decode route_begin have
  rows=8). Its "R=3 → 24.4 tok/s" is therefore a calibration artefact. Correct verdict: KILL, because adaptive
  verify length is already shipped.
- T2: KILL. r = 0.590 (re-run by the coordinator, matches), but the +5.7% survives the shuffle sabotage, so it is just
  "fewer rows", which is already adaptive (see T1). Its absolute MB proxy is ~5× too high.
- T3: NOT row-invariant. The dense GGUF tile choice depends on rows/lanes (`LinearGguf.cpp:195-206`, verified by the
  coordinator). The two-wave split and the seam row-0 pre-roll are blocked until a fixed-tile variant is proven bitwise.
- T4: KILL. Part A 2Q arena bypass best +7.0 MB/cycle (S=16, W=4), below the 15 kill line. Sabotage S=0 reproduces
  739.53. Part B live overlap measured 0.000 GB over the first ~96 s. That CONFLICTS with the engine config: expert
  reads use a cacheable descriptor (`SPLASH_EXPERT_READ_CACHE=1` + `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded`,
  `splash-chat:35`; `WeightSource.cpp:102-128`; `ExpertStore.cpp:386-395`). Gate0 shows 27.7% fast (>6 GB/s) read
  bytes and 4.3 GB file cache. The sidecar or the analysis is suspect (not resolved). The verdict does not depend on
  it, since Part A is a kill on its own.
- Spec 75 result: all four KILL or blocked. T1 is already shipped, T2 is just fewer rows, T3 is not row-invariant,
  T4 gains ≤ 7 MB.
