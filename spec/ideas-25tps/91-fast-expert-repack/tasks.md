# tasks
- [ ] T1 switch SPLASH_EXPERT_LOAD_KERNEL=old|fast in MoE::addExpertLoad (fast falls back to old until T3).
- [ ] T2 bitwise old-vs-fast test (R2), runnable via make target; initially fast==old so it passes trivially.
- [ ] T3 the fast kernel (designs A/B/C in plan.md), selected by the switch.
- [ ] T4 sabotage proof (R3), recorded.
- [ ] T5 microbenchmark old vs fast (R4), recorded.
- [ ] T6 full build + existing MoE/gguf tests (R5).
