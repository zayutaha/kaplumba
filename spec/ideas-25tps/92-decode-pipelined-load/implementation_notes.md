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
- Quick harness run69q.py (= run69 with Q_TURNS=2 turns, Q_TOKENS=192; user asked for short tests).
- q1 (MEASURED, no prediction at all, 2 reps interleaved): NOPRED 10.05 / 10.44; NP_PIPE2 10.69 / 11.16;
  NP_PIPE3 11.02 / 11.28 ⇒ pipeline +8% with zero guessing. Steady fp 10.42 → 10.49 GB (+70 MB, check). Still below
  the chat config with prediction (~14.1 tg4). q2 queued: P3 / P4 / P3+DEMAND_PIECE 1M / 512K.
- gpujob gotcha: killing a gpujob.py client does NOT remove its ~/.kaplumba/gpujobs/queue/*.json; the runner still
  runs it. Delete the queue file too.
