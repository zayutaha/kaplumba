# implementation notes

- 2026-11-24 agy (cxjob OK) T1–T6 done; committed agent/93-pen 40bd760 (20 files, +382/−54). Wire frame 114 → 118
  bytes (penalty_last_n i32 after min_p) ⇒ server/frontend.py + protocol.py MUST ship with the engine. Sabotage
  (no leaving adjustment) caught: "windowed penalties lane 0 L=63 N=64 row 2 token 42 wrote -12.429334 for -9.524445".
  Worker notes: worker-notes.md.
- Candidate stack-s93 = build-93 engine + server root (wt-stack copy + wt-93 frontend.py/protocol.py);
  launcher ~/.kaplumba/bin/splash-chat-s93; quick harness run69q93.py. Quick test + smoke running.
