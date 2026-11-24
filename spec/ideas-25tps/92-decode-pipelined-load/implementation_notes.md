# implementation notes

- 2026-11-24: Copilot worker failed (monthly quota). Sonnet subagent implemented T1–T5 in wt-92-pipe (uncommitted,
  +506/−18; notes in wt-92-pipe/out92/notes.md). Exactness: single moe_combine in fixed route-slot order
  (moe.metal:451-476); expert passes write only own tile rows ⇒ split is bitwise. Unit test --decode-pipeline passes
  R=2..4; 2 sabotages caught ("output DIFFERS"). Pre-existing HEAD failure: register-tile test missing
  moe_expert_gguf_sg. Eligibility excluded lookahead ⇒ inactive under chat config; follow-up asked to extend.
- A/B queued out92/ab1 (snapshot build-92ab): BASE / NOLA (LOOKAHEAD_PARTIAL=0) / PIPE2 / PIPE3 (both NOLA+pipeline).
