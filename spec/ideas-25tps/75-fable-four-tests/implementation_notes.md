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
