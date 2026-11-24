# tasks
- [x] T1 switch SPLASH_EXPERT_LOAD_KERNEL=old|fast in MoE::addExpertLoad (fast falls back to old until T3).
- [x] T2 bitwise old-vs-fast test (R2), runnable via make target; initially fast==old so it passes trivially.
- [x] T3 the fast kernel (designs A/B/C in plan.md), selected by the switch.
- [x] T4 sabotage proof (R3), recorded.
- [x] T5 microbenchmark old vs fast (R4), recorded.
- [x] T6 full build + existing MoE/gguf tests (R5).
Closed 2026-11-24: 1.14x on 6 experts, ~0.8 ms/cycle — not deployed.
