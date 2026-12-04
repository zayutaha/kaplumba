# DSpark for Qwen Next Flash in Splash

Load the pinned shadowpa0327 Qwen3.8 Flash Next DSpark checkpoint as an opt-in native Splash drafter. Compare it with the local DFlash2 drafter on the same existing IQ3 Qwen target and M4 Pro.

The user confirmed native Splash, identical target weights and hardware, and exact greedy verification. Keep Studio on its current build through the comparison. Preserve the existing DFlash2 route, BF16 target KV, and memory guard. Do not execute downloaded runtime code or substitute another model's draft.

1. Validate the downloaded BF16 checkpoint and configuration. Require its own mask token, capture positions, full-attention layout, Markov and confidence heads.
2. Generate proposals with the native DSpark backbone and its autoregressive Markov correction. Verify every proposed token using the existing target verifier. Do not silently reinterpret it as a DFlash2 checkpoint.
3. Compare greedy token IDs with target-only output and DFlash2 on identical prompts. Use interleaved single-request runs and report decode tokens per second, prompt tokens per second, first-token time, acceptance and physical footprint. Report settings and unsupported ranges explicitly.
4. Save the implementation and measured results. Studio production rollout is outside this comparison.

No open questions for the confirmed benchmark scope.
