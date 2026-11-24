# implementation notes

- 2026-11-24: Copilot worker failed (monthly quota). Sonnet subagent implemented T1–T5 in wt-92-pipe (uncommitted,
  +506/−18; notes in wt-92-pipe/out92/notes.md). Exactness: single moe_combine in fixed route-slot order
  (moe.metal:451-476); expert passes write only own tile rows ⇒ split is bitwise. Unit test --decode-pipeline passes
  R=2..4; 2 sabotages caught ("output DIFFERS"). Pre-existing HEAD failure: register-tile test missing
  moe_expert_gguf_sg. Eligibility excluded lookahead ⇒ inactive under chat config; follow-up asked to extend.
- A/B queued out92/ab1 (snapshot build-92ab): BASE / NOLA (LOOKAHEAD_PARTIAL=0) / PIPE2 / PIPE3 (both NOLA+pipeline).
- 2026-11-24 USER DIRECTIVE: "no predictions on our own" ⇒ no speculative/lookahead machinery at all. Cancelled
  s91nw, ab1, ab2 (all had prediction on). New A/B out92/np1 (3 reps, build-92la), every arm with
  READ_AHEAD=off, EARLY_AHEAD=0, LOOKAHEAD_PARTIAL=0, REUSE_DOWN=0: NOPRED / NP_PIPE2 / NP_PIPE3 / NP_REP2
  (repack cost with no prediction).
