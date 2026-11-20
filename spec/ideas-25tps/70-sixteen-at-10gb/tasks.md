# 70 tasks
Each task: files, intent, test. Mark [x] with commit hash when done.

## Phase 1
- [ ] T1 SSD timeline trace (ExpertStore.cpp, SsdReaders.cpp, BoundedTrace.hpp; flag SPLASH_SSD_TIMELINE). Test: unit
      test ring bounds; sabotage (drop done_ns) → analysis must flag; flag-off tok/s within noise.
- [ ] T2 Offline analysis script (bench/ssd_timeline.py): busy %, idle causes. Test: synthetic trace with known busy %.
- [ ] T3 Two traced runs at the 10.7 GB config → R2 gate verdict in implementation_notes.
- [ ] T4 Lever (a) per-arrival expert compute, flag-gated. Test: bit-identity vs off (ident suite), ABAB ×2.
- [ ] T5 Lever (b) earlier lookahead issue, flag-gated. Test: wasted bytes ≤+10%, ABAB ×2.
- [ ] T6 Lever (c) reader re-sweep on best of T4/T5; Phase 1 result table (R4).

## Phase 2
- [ ] T7 Offline multi-candidate τ bound (bench/multicand_bound.py). Test: brute-force small-vocab exactness check of
      the acceptance rule (accepted-token distribution == p within 3σ over 1e6 draws); sabotage the residual update → fails.
- [ ] T8 Row-cost probe at 10.7 GB: forced W=1..8 incl. sibling rows; fit T(W), bytes(W).
- [ ] T9 GO/NO-GO: predicted tok/s table; stop if max < 16.0.
- [ ] T10 Tree mask in verify attention + per-branch GDN state scratch. Test: tree of one chain == today's verify bitwise.
- [ ] T11 Exact multi-candidate acceptance in sampled verify (Runtime.cpp). Test: T7 rule unit test on engine code; greedy
      identical; same-seed regression.
- [ ] T12 Memory proof (/usr/bin/time -l, run69.py wired+cached gate, 1k/2k/8k + multi-turn).

## Phase 3 — software only
- [ ] T14 Rebase agent/carry onto wt-stack; R0 live per-turn hit/tg/s at 10.7 GB (4-turn sampled). Kill gate.
- [ ] T15 PROTECT_DECODE N sweep, ABAB ≥3 pairs; unit test victim order (sabotage: invert protection → fails); 4-turn greedy
      identity on/off; TTFT ≤ +3%.
- [ ] T16 Decode-cycle GPU profile; list fusable dense dispatches with predicted ms. Kill if < 3 ms/cycle.
- [ ] T17 Fused dense kernel(s), flag-gated. Test: bitwise identical outputs vs unfused (unit + ident suite; sabotage one
      output's reduction order → fails); ABAB ×2.

## Additional ideas (independent)
- [ ] T18 I1: `SPLASH_EXPERT_DECODE_BYTES` env experiment (~+0.8 GB arena), ABAB ≥3 pairs, footprint/peak/wired/
      cached/swap proof. Test: no code change needed; if a flag is added it must default off. Do NOT wire default.
- [ ] T19 I2: spec 15 measurements (GPU MoE kernel vs overhead/layer; CPU per-expert matvec). Test: 0.5 ms/expert
      gate; if passed, implement straggler path with fixed-order accumulation + bit-identity + sabotage; ABAB ×3.
- [ ] T20 I3: spec 45 variant (b) idle restore, only if T14 R0 supports. Test: greedy identity, TTFT ≤+3%,
      memory unchanged, ABAB ≥3 pairs; cover with sabotage (restore wrong experts → hit drops).
- [ ] T21 I1 decision: present numbers to user; NO default-on change without explicit confirmation.

## Final
- [ ] T13 Acceptance (stack of every kept lever from Phases 1–3) ABAB ≥3 pairs vs today's splash-chat; wire into splash-chat only if A1–A4 pass.
