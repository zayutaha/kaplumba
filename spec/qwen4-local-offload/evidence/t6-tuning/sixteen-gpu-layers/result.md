# Sixteen GPU-resident MoE layers, no draft (2026-12-05)

Two alternating A/B pairs used the established semantic prompt and 256 greedy output tokens, cache disabled, BF16 KV, 2K context, `--no-repack`, and the 12 GB guard. A uses `--cpu-moe`; B uses `--n-cpu-moe 24` (sixteen GPU-resident MoE layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, all CPU | 4.92 (4.88–4.96) pp/s | 12.24 (12.03–12.45) tg/s | 11.39 (11.30–11.48) s | 490.2–491.2 MB |
| B, sixteen GPU layers | 5.42 (5.36–5.47) pp/s | 14.48 (14.17–14.80) tg/s | 10.35 (10.25–10.46) s | 482.8–484.9 MB |

The GPU placement was about 18% faster in decode and 10% faster in prompt processing, but it changed greedy output. Both paired comparisons first diverged at generated token 61 (zero-based index 60): CPU token ID 2261, GPU token ID 5554. Reject under the exact-output requirement despite the speed gain. Repeated runs within each placement matched each other. Studio was restored and ready.
