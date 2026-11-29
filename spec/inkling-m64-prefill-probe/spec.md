# Inkling M64 MoE prefill probe

## Goal

Test whether using Splash's existing 64-row MoE expert kernels on this 20-core M4 Pro reduces cold 8K and 16K prefill time. The production profile attributes 53–56% of prefill GPU time to the M32 expert gate/up and down kernels; the existing calibration already contains tested M64 variants but leaves them disabled on Apple9 because the 10-core M4 showed no gain and larger Apple9 GPUs had not been measured.

## Non-goals and restrictions

- Change only kernel selection for prefill on Apple9 with exactly 20 planned GPU cores; keep M32 for other devices and all decode requests.
- Reuse existing M64 Metal functions from the installed `splash.metallib`; do not write shader code or alter Metal libraries.
- Keep exact GGUF weights, BF16 KV, sampler, model quality, 8 GiB expert cap, 17 GiB limit, and context.
- Do not increase workspace or cache allocation, add batching, or change weights/KV values.
- Do not change UI, prompt, cache, or service settings.

## Requirements

1. For the Inkling shape (8 routed experts of 128), select M64 only for prefill chunks with at least 64 routes per expert (1,024 tokens); shorter prefill and all decode remain M32/M8 as before.
2. Add boundary tests for Apple9 20-core selection and prove Apple9 10/other-core and Apple10 device selections retain their existing calibration.
3. Sabotage the new calibration to its old M32-only value and confirm the boundary test fails, then restore and rerun tests.
4. Verify the reused M64 shader functions exist in the exact installed Metal library and compare candidate vs original production MoE outputs for the Inkling shape. The comparator must use production kernels, not a test-only gate path. Synthetic deterministic fixture parity is a prerequisite for, but does not replace, live exact-model output parity.
5. Run three cold 8K and three cold 16K prefill samples per arm, interleaved on one model process at a time. Report per-run throughput, paired differences, prompt/cache state, sampled output, and exact native footprint.
6. Accept only if M64 is actually dispatched, all exactness checks pass, candidate prefill improves beyond baseline spread, and native footprint does not grow. Otherwise revert the selection change.

## Acceptance criteria

- The selection test fails under deliberate old-calibration sabotage and passes after restoration.
- Production M32/M64 fixture comparator proves bitwise output parity at 1,024 and 2,048 rows and fails under deliberate output corruption; available CPU execution-plan tests pass. Record any unavailable broader suite and its toolchain blocker.
- The live candidate dispatch profile shows M64 for qualifying prefill chunks and no M64 for decode/short chunks.
- All six per-size candidate samples have exact visible output parity and fit the baseline footprint; prefill improvement exceeds paired baseline variation.
- The original backend is restored if any gate fails. Report evidence and the decision.

## Open questions

None. The candidate's sole variable is M64 selection for 20-core Apple9 prefill.
