# Tasks
- [x] T0 — Interview answered (footprint metric; keep prefix cache; branch restore may be slower: no; SSD writes yes; two-chat server off: yes; 32k only).
- [ ] T1 — Stop the live Studio backend (PID 47859, port 9321, engine lock holder) so measurements can run. NEEDS USER APPROVAL.
- [ ] T2 — L1 baseline at 32k, lanes=2, interleaved medians (R1, R2).
- [ ] T3 — L2 lanes=1 at 32k (R3).
- [ ] T4 — L3 allocator slack at 32k (R4).
- [ ] T5 — L4 disk-backed older local pages, measured on the engine (R5, R6). Depends on Codex T5/T6.
- [ ] T6 — L5 idle-only scratch release (R6). Only if the gap remains.
- [ ] T7 — Final: acceptance check and report (1 GiB or not).
