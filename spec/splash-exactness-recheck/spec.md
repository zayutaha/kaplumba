# splash-exactness-recheck

## Goal
Determine whether Splash (Qwen3.8-Flash-Next IQ3_S target + DFlash2 draft, binary sha 38942cbe...) still emits output that differs from the target's own greedy decode when the number of verified draft rows changes (`--verify-rows auto|fixed2|fixed3|all`), as seen earlier at output tokens 34 and 108 (spec/splash-dflash-50tps-100cache implementation_notes.md:145,151,153). If it does, find out why (near-tie numerics vs real state/rollback bug).

## Non-goals / restrictions
- Diagnosis only. Do NOT modify Splash source, the runtime copy in ~/.kaplumba/splash-runtime, or the model.
- One model process at a time; run directly, wrapped in `/usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock`; exit 75 = busy, retry; 18 GiB guard stays on.
- Never leave a server running.

## Requirements
1. R1: Run arms T (SPLASH_DECODE_MODE=target-only-greedy), auto, fixed2, fixed3, all; greedy, temperature 0, seed 42, same binary/env.
2. R2: Prompts: prose (1024 out), code (512), repetition (512), long-context ~2k tokens (512).
3. R3: Compare emitted token IDs (SPLASH_TOKEN_TRACE) per arm vs T; report identical, first divergence index, tokens around it.
4. R4: Determinism: T twice and auto twice.
5. R5: For each divergence, determine near-tie numerics vs bug; margins if obtainable.
6. R6: Read-only review of GDN-state and KV rollback after partial acceptance, cited file:line.
7. R7: evidence/ with per-run outputs and a summary table; verdict here and in implementation_notes.md.

## Acceptance criteria
- Summary table arm x prompt in evidence/summary.md; commands, binary sha and footprint in implementation_notes.md; no server left running.

## Open questions
- None (user approved). Known limitation to resolve: server CLI accepts only auto|all; fixed2/fixed3 need a wrapper `--binary` script (bench/).

## Verdict
(pending)
