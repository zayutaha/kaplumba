# implementation notes

- 2026-11-24 agy (cxjob OK) T1–T6 done; committed agent/93-pen 40bd760 (20 files, +382/−54). Wire frame 114 → 118
  bytes (penalty_last_n i32 after min_p) ⇒ server/frontend.py + protocol.py MUST ship with the engine. Sabotage
  (no leaving adjustment) caught: "windowed penalties lane 0 L=63 N=64 row 2 token 42 wrote -12.429334 for -9.524445".
  Worker notes: worker-notes.md.
- Candidate stack-s93 = build-93 engine + server root (wt-stack copy + wt-93 frontend.py/protocol.py);
  launcher ~/.kaplumba/bin/splash-chat-s93; quick harness run69q93.py. Quick test + smoke running.
- Quick test (MEASURED, stack-s93 via splash-chat-s93, 2 reps): 12.72 / 13.12 tok/s (s92 same-day 13.34/13.23: within
  noise), steady 10.41 GB, peak 11.32–11.35. Smoke: 12.51 / 12.79 tok/s, coherent text.
- Identity (greedy, s92 vs s93, both Q8 drafter + 4540M; ON arm uses the s93 server root): 4/4 MD5 bit-identical,
  sabotage caught. DEPLOYED: splash-chat ROOT → bin/stack-s93/root, BIN → bin/stack-s93/splash
  (backup splash-chat.bak-20261124c). Sampled chat now uses penalty_last_n = 64 by default (Strata semantics).
