# plan
Profile one decode step with the GPU profiler (Metal System Trace or engine's per-kernel timers); classify 57 ms into kernel time vs launch gaps vs CPU dispatch; fuse the worst offenders (router+topk+gather, lookahead router chain, norm+residual); consider one indirect command buffer per layer. Each fusion A/B'd ABAB x3 on the same prompt, exact-output check.
