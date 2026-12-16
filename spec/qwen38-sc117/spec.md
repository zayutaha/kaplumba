# Goal
Run SC117 Qwen3.8 Flash Next IQ3_S with the incoai DFlash2 Q4_K_M and Q8_0 variants in Studio using the local Strata configuration.
## Restrictions
One model at a time. Keep the engine lock and 18 GiB guard. No precision changes to target, unverified decoding, cloud or additional hardware. Restore Inkling.
## Requirements
1. Verify all four files by SHA256.
2. Expose independent prepared variants sharing target storage.
3. Measure actual memory and speed at the existing approximately 10 GB setting and test safe tuning.
## Acceptance
Verified files, working picker, generated answers and comparable timings and memory for each variant, restore verified.
## Open questions
None.

## Confirmed expansion
4. A local event trigger waits without LLM calls. Luna handles the completed download handoff. Only after all four hashes pass, Claude Code Opus at medium orchestrates, implements and tests the ideas in plan.md. Use OpenCode opencode/muse-ember-1.1-free first for implementation, agy gemini-4-hydrogen-medium on exhaustion, then Claude's Haiku subagents. Do not delegate to other models.
5. At the existing roughly 10 GB profile require at least 30 generated tokens/s on EACH long prose prompt on EACH repeated run. Preserve target output quality. Record misses honestly. Never label an estimate, draft throughput or peak burst as achieved.
## Amendment 2026-12-15 (coordinator, from measured blockers — not a user decision)
- The ~10 GB profile cannot be run on this Mac today: stack-s110 (the only engine that supports the 4540M profile, packed experts and the s110 knobs) hangs compiling Metal kernels on macOS 27.0 (26A5425a); Studio's stock engine 1.7.3 refuses `--expert-memory` below 7931 MiB ("less than its smallest store"). Its working minimum, Studio's own 8G, is ~15–16 GB footprint (under the 18 GiB guard).
- Therefore R3/R5 are measured on the stock engine at 8G and reported as a miss of the 10 GB profile; the 30 tok/s gate is still evaluated on every run and reported honestly. The Studio picker is routed to the stock engine at 8G (safe default) instead of stack-s110. No source for stack-s110 exists, so engine-code ideas 3–7 are recorded as blocked, not attempted.

## Continued user mandate, Dec 15
T6. Continue implementation with Opus medium now. Stock misses and the first startup failure are not completion. The only success gate remains live 30 generated t/s on every sustained prose run, ~10 GB and verified quality. Include DFlash2 Q4 and Q8. Preserve Studio and restore Inkling between campaigns and on exit.

## Deployment directive
6. User ended 30 t/s campaign. Deploy the measured T6 Q4 and Q8 engine to the existing Studio picker entries, allow normal Studio cache selection, leave Q4 ready.
