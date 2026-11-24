# plan
T1 (worker): SPLASH_HIDDEN_TRACE in the decode MoE path (find where the router input buffer is formed for each block in Qwen4ExpTarget.cpp / ops MoE route; copy rows to host after the block command buffer completes, reuse SPLASH_MOE_TRACE plumbing for cycle ids). T2 tests. T3 coordinator runs. T4 offline train/score.
