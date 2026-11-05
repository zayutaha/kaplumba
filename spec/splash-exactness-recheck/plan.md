# Plan
- bench/exact_ab.py: one server per arm (port 18811), launch like README.md, BASE_ENV, `--verify-rows auto` (server arg), ROOT/PYTHON/BINARY via ~/.kaplumba/splash-runtime. For fixedN, `--binary` points to bench/wrap-fixedN.sh which `exec`s the real binary appending `--verify-rows fixedN` (server CLI restricts choices to auto|all; native main.mm:156 accepts fixed1/2/3). Original harness is not edited.
- Env per run: SPLASH_TOKEN_TRACE (emitted token IDs per request), SPLASH_DECODE_TRACE (per-cycle verified/accepted/retained rows), limit raised. Each server serves the 4 prompts in fixed order.
- bench/compare.py: parse token traces, compare to T, first divergence, context, divergent cycle from decode trace.
- Footprint via pfp (proc_pid_rusage), swap before/after.
- No logit dump exists in the engine (no logprobs in server, no logit env flag); margin is inferred indirectly (see notes).
- Requirement -> task: R1-R3 -> T1,T2; R4 -> T2; R5 -> T3; R6 -> T4; R7 -> T5.
Risks: auto's verify budget is learned online (timing driven), so run-to-run variation is expected; tracing might perturb timing but not shaders.
